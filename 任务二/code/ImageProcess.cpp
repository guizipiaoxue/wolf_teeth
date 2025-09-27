#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <iostream>
#include <string>
#include <exception>
#include <vector>
#include <algorithm>
#include <iomanip>
#include <sstream>
#include <cfloat>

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
    void checkImageLoaded() const {
        if (!isLoaded || image.empty()) {
            throw ImageProcessException("图像未加载或为空！请先成功加载图像。");
        }
    }
    
    // 验证文件扩展名
    bool isValidImageFormat(const std::string& path) const {
        std::vector<std::string> validFormats = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"};
        std::string extension = path.substr(path.find_last_of("."));
        std::transform(extension.begin(), extension.end(), extension.begin(), ::tolower);
        
        for (const auto& format : validFormats) {
            if (extension == format) {
                return true;
            }
        }
        return false;
    }

public:
    // 构造函数
    ImageProcessor() : isLoaded(false) {
        std::cout << "ImageProcessor 初始化完成" << std::endl;
    }
    
    // 带路径的构造函数
    ImageProcessor(const std::string& path) : imagePath(path), isLoaded(false) {
        loadImage(path);
    }
    
    // 析构函数
    ~ImageProcessor() {
        if (!image.empty()) {
            image.release();
        }
        std::cout << "ImageProcessor 资源已释放" << std::endl;
    }
    
    // 加载图像
    bool loadImage(const std::string& path) {
        try {
            imagePath = path;
            
            // 检查文件路径是否为空
            if (path.empty()) {
                throw ImageProcessException("图像路径不能为空！");
            }
            
            // 检查文件格式
            if (!isValidImageFormat(path)) {
                throw ImageProcessException("不支持的图像格式！支持的格式：JPG, PNG, BMP, TIFF, WEBP");
            }
            
            // 尝试加载图像
            image = cv::imread(path, cv::IMREAD_COLOR);
            
            // 检查是否成功加载
            if (image.empty()) {
                throw ImageProcessException("无法加载图像：" + path + " (文件不存在或格式不支持)");
            }
            
            isLoaded = true;
            std::cout << "图像加载成功：" << path << std::endl;
            std::cout << "图像尺寸：" << image.cols << "x" << image.rows << std::endl;
            std::cout << "通道数：" << image.channels() << std::endl;
            
            return true;
            
        } catch (const ImageProcessException& e) {
            std::cerr << "图像加载错误：" << e.what() << std::endl;
            isLoaded = false;
            return false;
        } catch (const cv::Exception& e) {
            std::cerr << "OpenCV错误：" << e.what() << std::endl;
            isLoaded = false;
            return false;
        }
    }
    
    // 获取图像尺寸
    cv::Size getImageSize() const {
        checkImageLoaded();
        return cv::Size(image.cols, image.rows);
    }
    
    // 获取图像宽度
    int getWidth() const {
        checkImageLoaded();
        return image.cols;
    }
    
    // 获取图像高度
    int getHeight() const {
        checkImageLoaded();
        return image.rows;
    }
    
    // 获取通道数
    int getChannels() const {
        checkImageLoaded();
        return image.channels();
    }
    
    // 获取像素数据（返回副本，保护原始数据）
    cv::Mat getPixelData() const {
        checkImageLoaded();
        return image.clone();
    }
    
    // 获取原始图像引用（用于高级操作）
    const cv::Mat& getImage() const {
        checkImageLoaded();
        return image;
    }
    
    // 预处理功能1：RGB转灰度图
    cv::Mat convertToGray() const {
        checkImageLoaded();
        
        cv::Mat grayImage;
        if (image.channels() == 3) {
            cv::cvtColor(image, grayImage, cv::COLOR_BGR2GRAY);
            std::cout << "已转换为灰度图像" << std::endl;
        } else if (image.channels() == 1) {
            grayImage = image.clone();
            std::cout << "图像已经是灰度图像" << std::endl;
        } else {
            throw ImageProcessException("不支持的图像通道数：" + std::to_string(image.channels()));
        }
        
        return grayImage;
    }
    
    // 预处理功能2：均值模糊去噪
    cv::Mat applyMeanBlur(int kernelSize = 5) const {
        checkImageLoaded();
        
        if (kernelSize <= 0 || kernelSize % 2 == 0) {
            throw ImageProcessException("卷积核大小必须为正奇数！");
        }
        
        cv::Mat blurredImage;
        cv::blur(image, blurredImage, cv::Size(kernelSize, kernelSize));
        
        std::cout << "已应用均值模糊去噪，卷积核大小：" << kernelSize << "x" << kernelSize << std::endl;
        return blurredImage;
    }
    
    // 预处理功能3：高斯模糊
    cv::Mat applyGaussianBlur(int kernelSize = 5, double sigmaX = 1.0, double sigmaY = 1.0) const {
        checkImageLoaded();
        
        if (kernelSize <= 0 || kernelSize % 2 == 0) {
            throw ImageProcessException("卷积核大小必须为正奇数！");
        }
        
        cv::Mat blurredImage;
        cv::GaussianBlur(image, blurredImage, cv::Size(kernelSize, kernelSize), sigmaX, sigmaY);
        
        std::cout << "已应用高斯模糊，卷积核大小：" << kernelSize << "x" << kernelSize 
                  << "，σx=" << sigmaX << "，σy=" << sigmaY << std::endl;
        return blurredImage;
    }
    
    // 预处理功能4：直方图均衡化
    cv::Mat applyHistogramEqualization() const {
        checkImageLoaded();
        
        cv::Mat result;
        if (image.channels() == 1) {
            // 灰度图像直接均衡化
            cv::equalizeHist(image, result);
        } else if (image.channels() == 3) {
            // 彩色图像转换到HSV空间，只对V通道均衡化
            cv::Mat hsv, equalizedHsv;
            cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);
            
            std::vector<cv::Mat> hsvChannels;
            cv::split(hsv, hsvChannels);
            
            cv::equalizeHist(hsvChannels[2], hsvChannels[2]);  // 均衡化V通道
            
            cv::merge(hsvChannels, equalizedHsv);
            cv::cvtColor(equalizedHsv, result, cv::COLOR_HSV2BGR);
        } else {
            throw ImageProcessException("不支持的图像通道数进行直方图均衡化");
        }
        
        std::cout << "已应用直方图均衡化" << std::endl;
        return result;
    }
    
    // 灯条阈值分割功能
    cv::Mat detectLightStrips(int brightThreshold = 200, 
                             const cv::Scalar& colorLower = cv::Scalar(0, 0, 200),
                             const cv::Scalar& colorUpper = cv::Scalar(180, 255, 255)) const {
        checkImageLoaded();
        
        cv::Mat result;
        cv::Mat hsvImage, grayImage;
        
        std::cout << "\n=== 灯条检测处理开始 ===" << std::endl;
        
        // 方法1：基于亮度的阈值分割
        std::cout << "步骤1：基于亮度进行阈值分割..." << std::endl;
        cv::cvtColor(image, grayImage, cv::COLOR_BGR2GRAY);
        
        cv::Mat brightnessMask;
        cv::threshold(grayImage, brightnessMask, brightThreshold, 255, cv::THRESH_BINARY);
        
        std::cout << "亮度阈值：" << brightThreshold << std::endl;
        
        // 方法2：基于颜色的HSV分割（检测蓝色/红色灯条）
        std::cout << "步骤2：基于颜色进行HSV分割..." << std::endl;
        cv::cvtColor(image, hsvImage, cv::COLOR_BGR2HSV);
        
        cv::Mat colorMask;
        cv::inRange(hsvImage, colorLower, colorUpper, colorMask);
        
        std::cout << "HSV颜色范围：Lower=" << colorLower << ", Upper=" << colorUpper << std::endl;
        
        // 组合两种方法的结果
        std::cout << "步骤3：组合亮度和颜色掩码..." << std::endl;
        cv::bitwise_or(brightnessMask, colorMask, result);
        
        // 形态学操作去除噪声
        std::cout << "步骤4：形态学操作去噪..." << std::endl;
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(result, result, cv::MORPH_OPEN, kernel);  // 开运算去噪
        cv::morphologyEx(result, result, cv::MORPH_CLOSE, kernel); // 闭运算填补
        
        // 统计检测结果
        int lightPixels = cv::countNonZero(result);
        int totalPixels = result.rows * result.cols;
        double percentage = (double)lightPixels / totalPixels * 100;
        
        std::cout << "检测到灯条像素：" << lightPixels << "/" << totalPixels 
                  << " (" << std::fixed << std::setprecision(2) << percentage << "%)" << std::endl;
        std::cout << "=== 灯条检测处理完成 ===" << std::endl;
        
        return result;
    }
    
    // 高级灯条检测（基于轮廓分析）
    cv::Mat detectLightStripsAdvanced(int minArea = 100, int maxArea = 10000, 
                                     double minAspectRatio = 2.0, double maxAspectRatio = 10.0) const {
        checkImageLoaded();
        
        std::cout << "\n=== 高级灯条检测开始 ===" << std::endl;
        
        // 先进行基本的阈值分割
        cv::Mat binaryMask = detectLightStrips();
        
        // 查找轮廓
        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(binaryMask, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        
        std::cout << "找到轮廓数量：" << contours.size() << std::endl;
        
        // 创建结果图像
        cv::Mat result = cv::Mat::zeros(image.size(), CV_8UC1);
        
        int validLightStrips = 0;
        
        for (size_t i = 0; i < contours.size(); i++) {
            // 计算轮廓面积
            double area = cv::contourArea(contours[i]);
            
            if (area < minArea || area > maxArea) {
                continue;
            }
            
            // 计算最小外接矩形
            cv::RotatedRect rect = cv::minAreaRect(contours[i]);
            
            // 计算长宽比
            double width = std::min(rect.size.width, rect.size.height);
            double height = std::max(rect.size.width, rect.size.height);
            double aspectRatio = height / width;
            
            // 检查长宽比是否符合灯条特征
            if (aspectRatio >= minAspectRatio && aspectRatio <= maxAspectRatio) {
                // 绘制有效的灯条轮廓
                cv::drawContours(result, contours, (int)i, cv::Scalar(255), cv::FILLED);
                validLightStrips++;
                
                std::cout << "有效灯条 #" << validLightStrips 
                          << "：面积=" << area 
                          << "，长宽比=" << std::fixed << std::setprecision(2) << aspectRatio
                          << "，角度=" << rect.angle << "°" << std::endl;
            }
        }
        
        std::cout << "检测到有效灯条数量：" << validLightStrips << std::endl;
        std::cout << "=== 高级灯条检测完成 ===" << std::endl;
        
        return result;
    }
    
    // 装甲板灯条特征筛选和可视化
    struct LightStripInfo {
        cv::RotatedRect rotatedRect;      // 旋转矩形
        cv::Rect boundingRect;            // 外接矩形
        double area;                      // 面积
        double aspectRatio;               // 长宽比
        double angle;                     // 角度
        cv::Point2f center;               // 中心点
        int contourIndex;                 // 轮廓索引
    };
    
    std::vector<LightStripInfo> extractLightStripFeatures(const cv::Mat& binaryImage,
                                                          int minArea = 50, 
                                                          int maxArea = 20000,
                                                          double minAspectRatio = 1.5, 
                                                          double maxAspectRatio = 15.0,
                                                          double minAngle = -45.0,
                                                          double maxAngle = 45.0) const {
        std::vector<LightStripInfo> validLightStrips;
        
        // 查找轮廓
        std::vector<std::vector<cv::Point>> contours;
        std::vector<cv::Vec4i> hierarchy;
        cv::findContours(binaryImage, contours, hierarchy, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        
        std::cout << "\n=== 装甲板灯条特征提取 ===" << std::endl;
        std::cout << "总轮廓数量：" << contours.size() << std::endl;
        std::cout << "筛选条件：" << std::endl;
        std::cout << "  面积范围：[" << minArea << ", " << maxArea << "]" << std::endl;
        std::cout << "  长宽比范围：[" << minAspectRatio << ", " << maxAspectRatio << "]" << std::endl;
        std::cout << "  角度范围：[" << minAngle << "°, " << maxAngle << "°]" << std::endl;
        std::cout << std::string(50, '-') << std::endl;
        
        for (size_t i = 0; i < contours.size(); i++) {
            // 轮廓面积筛选
            double area = cv::contourArea(contours[i]);
            if (area < minArea || area > maxArea) {
                continue;
            }
            
            // 计算外接矩形
            cv::Rect boundingRect = cv::boundingRect(contours[i]);
            
            // 计算最小外接矩形（旋转矩形）
            cv::RotatedRect rotatedRect = cv::minAreaRect(contours[i]);
            
            // 计算长宽比
            double width = std::min(rotatedRect.size.width, rotatedRect.size.height);
            double height = std::max(rotatedRect.size.width, rotatedRect.size.height);
            double aspectRatio = (width > 0) ? height / width : 0;
            
            // 长宽比筛选
            if (aspectRatio < minAspectRatio || aspectRatio > maxAspectRatio) {
                continue;
            }
            
            // 角度筛选（灯条通常是垂直或接近垂直的）
            double angle = rotatedRect.angle;
            // OpenCV的角度范围是-90到0，需要转换
            if (rotatedRect.size.width < rotatedRect.size.height) {
                angle += 90;
            }
            
            // 将角度标准化到[-90, 90]范围
            while (angle > 90) angle -= 180;
            while (angle < -90) angle += 180;
            
            if (angle < minAngle || angle > maxAngle) {
                continue;
            }
            
            // 创建灯条信息结构
            LightStripInfo stripInfo;
            stripInfo.rotatedRect = rotatedRect;
            stripInfo.boundingRect = boundingRect;
            stripInfo.area = area;
            stripInfo.aspectRatio = aspectRatio;
            stripInfo.angle = angle;
            stripInfo.center = rotatedRect.center;
            stripInfo.contourIndex = (int)i;
            
            validLightStrips.push_back(stripInfo);
            
            // 输出详细信息
            std::cout << "灯条 #" << validLightStrips.size() 
                      << " [轮廓" << i << "]:" << std::endl;
            std::cout << "  面积: " << std::fixed << std::setprecision(1) << area << " 像素" << std::endl;
            std::cout << "  外接矩形: (" << boundingRect.x << "," << boundingRect.y 
                      << ") " << boundingRect.width << "×" << boundingRect.height << std::endl;
            std::cout << "  旋转矩形: 中心(" << std::setprecision(1) << rotatedRect.center.x 
                      << "," << rotatedRect.center.y << ") "
                      << "尺寸(" << rotatedRect.size.width << "×" << rotatedRect.size.height << ")" << std::endl;
            std::cout << "  长宽比: " << std::setprecision(2) << aspectRatio << std::endl;
            std::cout << "  角度: " << std::setprecision(1) << angle << "°" << std::endl;
            std::cout << std::string(30, '-') << std::endl;
        }
        
        std::cout << "筛选结果：" << validLightStrips.size() << "/" << contours.size() 
                  << " 个轮廓符合灯条特征" << std::endl;
        std::cout << "=== 特征提取完成 ===" << std::endl;
        
        return validLightStrips;
    }
    
    // 在原始图像上标记灯条
    cv::Mat visualizeLightStrips(const std::vector<LightStripInfo>& lightStrips,
                                bool showDetails = true,
                                const cv::Scalar& rectColor = cv::Scalar(0, 255, 0),
                                const cv::Scalar& centerColor = cv::Scalar(0, 0, 255),
                                const cv::Scalar& textColor = cv::Scalar(255, 255, 0)) const {
        checkImageLoaded();
        
        // 创建结果图像（原始图像的副本）
        cv::Mat result = image.clone();
        
        std::cout << "\n=== 灯条可视化标记 ===" << std::endl;
        std::cout << "标记 " << lightStrips.size() << " 个灯条..." << std::endl;
        
        for (size_t i = 0; i < lightStrips.size(); i++) {
            const auto& strip = lightStrips[i];
            
            // 1. 绘制外接矩形（绿色）
            cv::rectangle(result, strip.boundingRect, rectColor, 2);
            
            // 2. 绘制旋转矩形（蓝色）
            cv::Point2f vertices[4];
            strip.rotatedRect.points(vertices);
            for (int j = 0; j < 4; j++) {
                cv::line(result, vertices[j], vertices[(j + 1) % 4], cv::Scalar(255, 0, 0), 2);
            }
            
            // 3. 绘制中心点（红色圆圈）
            cv::circle(result, strip.center, 5, centerColor, -1);
            
            // 4. 添加标号和详细信息
            if (showDetails) {
                // 标号
                std::string labelNum = std::to_string(i + 1);
                cv::putText(result, labelNum, 
                           cv::Point(strip.boundingRect.x - 10, strip.boundingRect.y - 10),
                           cv::FONT_HERSHEY_SIMPLEX, 0.8, textColor, 2);
                
                // 面积信息
                std::string areaText = "A:" + std::to_string((int)strip.area);
                cv::putText(result, areaText,
                           cv::Point(strip.boundingRect.x, strip.boundingRect.y + strip.boundingRect.height + 15),
                           cv::FONT_HERSHEY_SIMPLEX, 0.4, textColor, 1);
                
                // 长宽比信息
                std::stringstream ss;
                ss << "R:" << std::fixed << std::setprecision(1) << strip.aspectRatio;
                cv::putText(result, ss.str(),
                           cv::Point(strip.boundingRect.x, strip.boundingRect.y + strip.boundingRect.height + 30),
                           cv::FONT_HERSHEY_SIMPLEX, 0.4, textColor, 1);
                
                // 角度信息
                std::string angleText = "∠:" + std::to_string((int)strip.angle) + "°";
                cv::putText(result, angleText,
                           cv::Point(strip.boundingRect.x, strip.boundingRect.y + strip.boundingRect.height + 45),
                           cv::FONT_HERSHEY_SIMPLEX, 0.4, textColor, 1);
            }
        }
        
        // 添加标题信息
        std::string title = "Light Strips Detected: " + std::to_string(lightStrips.size());
        cv::putText(result, title, cv::Point(10, 30), 
                   cv::FONT_HERSHEY_SIMPLEX, 1.0, cv::Scalar(255, 255, 255), 2);
        
        // 添加图例
        if (showDetails && !lightStrips.empty()) {
            int legendY = 60;
            cv::putText(result, "Legend:", cv::Point(10, legendY), 
                       cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 1);
            
            cv::rectangle(result, cv::Point(10, legendY + 10), cv::Point(30, legendY + 25), rectColor, 2);
            cv::putText(result, "Bounding Rect", cv::Point(35, legendY + 22), 
                       cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
            
            cv::rectangle(result, cv::Point(10, legendY + 30), cv::Point(30, legendY + 45), cv::Scalar(255, 0, 0), 2);
            cv::putText(result, "Rotated Rect", cv::Point(35, legendY + 42), 
                       cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
            
            cv::circle(result, cv::Point(20, legendY + 55), 3, centerColor, -1);
            cv::putText(result, "Center Point", cv::Point(35, legendY + 58), 
                       cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
        }
        
        std::cout << "可视化标记完成" << std::endl;
        std::cout << "图例说明：" << std::endl;
        std::cout << "  绿色矩形 - 外接矩形" << std::endl;
        std::cout << "  蓝色矩形 - 旋转矩形" << std::endl;
        std::cout << "  红色圆点 - 中心点" << std::endl;
        std::cout << "  黄色文字 - 特征信息 (A:面积, R:长宽比, ∠:角度)" << std::endl;
        std::cout << "=== 可视化完成 ===" << std::endl;
        
        return result;
    }
    
    // 完整的灯条检测和可视化流程
    cv::Mat processArmorPlateDetection(const std::string& outputPrefix = "armor_detection") const {
        checkImageLoaded();
        
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "装甲板灯条检测完整流程" << std::endl;
        std::cout << std::string(60, '=') << std::endl;
        
        // 步骤1：生成二值化图像
        std::cout << "\n步骤1：生成二值化图像..." << std::endl;
        cv::Mat binaryImage = detectLightStrips(180);  // 降低阈值以检测更多候选区域
        saveImage(binaryImage, outputPrefix + "_binary.jpg");
        
        // 步骤2：提取灯条特征
        std::cout << "\n步骤2：提取灯条特征..." << std::endl;
        std::vector<LightStripInfo> lightStrips = extractLightStripFeatures(
            binaryImage,
            100,    // 最小面积
            15000,  // 最大面积  
            2.0,    // 最小长宽比
            12.0,   // 最大长宽比
            -30.0,  // 最小角度
            30.0    // 最大角度
        );
        
        // 步骤3：在原图上标记结果
        std::cout << "\n步骤3：生成可视化结果..." << std::endl;
        cv::Mat visualResult = visualizeLightStrips(lightStrips, true);
        saveImage(visualResult, outputPrefix + "_result.jpg");
        
        // 步骤4：生成统计报告
        std::cout << "\n步骤4：生成检测报告..." << std::endl;
        generateDetectionReport(lightStrips);
        
        std::cout << "\n" << std::string(60, '=') << std::endl;
        std::cout << "装甲板检测流程完成！" << std::endl;
        std::cout << "输出文件：" << std::endl;
        std::cout << "  - " << outputPrefix << "_binary.jpg (二值化图像)" << std::endl;
        std::cout << "  - " << outputPrefix << "_result.jpg (检测结果)" << std::endl;
        std::cout << std::string(60, '=') << std::endl;
        
        return visualResult;
    }
    
    // 生成检测报告
    void generateDetectionReport(const std::vector<LightStripInfo>& lightStrips) const {
        std::cout << "\n=== 装甲板检测报告 ===" << std::endl;
        std::cout << "图像信息：" << getWidth() << "×" << getHeight() << " 像素" << std::endl;
        std::cout << "检测到的灯条数量：" << lightStrips.size() << std::endl;
        
        if (lightStrips.empty()) {
            std::cout << "未检测到符合条件的灯条！" << std::endl;
            return;
        }
        
        // 统计信息
        double totalArea = 0, minArea = DBL_MAX, maxArea = 0;
        double totalAspectRatio = 0, minAspectRatio = DBL_MAX, maxAspectRatio = 0;
        double totalAngle = 0, minAngle = DBL_MAX, maxAngle = -DBL_MAX;
        
        for (const auto& strip : lightStrips) {
            totalArea += strip.area;
            minArea = std::min(minArea, strip.area);
            maxArea = std::max(maxArea, strip.area);
            
            totalAspectRatio += strip.aspectRatio;
            minAspectRatio = std::min(minAspectRatio, strip.aspectRatio);
            maxAspectRatio = std::max(maxAspectRatio, strip.aspectRatio);
            
            totalAngle += std::abs(strip.angle);
            minAngle = std::min(minAngle, std::abs(strip.angle));
            maxAngle = std::max(maxAngle, std::abs(strip.angle));
        }
        
        double avgArea = totalArea / lightStrips.size();
        double avgAspectRatio = totalAspectRatio / lightStrips.size();
        double avgAngle = totalAngle / lightStrips.size();
        
        std::cout << "\n特征统计：" << std::endl;
        std::cout << "面积 - 平均:" << std::fixed << std::setprecision(1) << avgArea 
                  << " 范围:[" << minArea << ", " << maxArea << "]" << std::endl;
        std::cout << "长宽比 - 平均:" << std::setprecision(2) << avgAspectRatio 
                  << " 范围:[" << minAspectRatio << ", " << maxAspectRatio << "]" << std::endl;
        std::cout << "角度 - 平均:" << std::setprecision(1) << avgAngle 
                  << "° 范围:[" << minAngle << "°, " << maxAngle << "°]" << std::endl;
        
        // 检查是否可能构成装甲板对（两个灯条）
        if (lightStrips.size() >= 2) {
            std::cout << "\n装甲板对分析：" << std::endl;
            for (size_t i = 0; i < lightStrips.size(); i++) {
                for (size_t j = i + 1; j < lightStrips.size(); j++) {
                    const auto& strip1 = lightStrips[i];
                    const auto& strip2 = lightStrips[j];
                    
                    // 计算两个灯条中心的距离
                    double distance = cv::norm(strip1.center - strip2.center);
                    
                    // 计算两个灯条的角度差
                    double angleDiff = std::abs(strip1.angle - strip2.angle);
                    
                    // 计算两个灯条的长宽比差
                    double ratioDiff = std::abs(strip1.aspectRatio - strip2.aspectRatio);
                    
                    std::cout << "灯条对 (" << (i+1) << "," << (j+1) << "):" 
                              << " 距离=" << std::setprecision(1) << distance
                              << " 角度差=" << std::setprecision(1) << angleDiff << "°"
                              << " 长宽比差=" << std::setprecision(2) << ratioDiff << std::endl;
                }
            }
        }
        
        std::cout << "=== 报告完成 ===" << std::endl;
    }
    
    // 保存图像
    bool saveImage(const cv::Mat& img, const std::string& filename) const {
        try {
            bool success = cv::imwrite(filename, img);
            if (success) {
                std::cout << "图像已保存：" << filename << std::endl;
            } else {
                throw ImageProcessException("保存图像失败：" + filename);
            }
            return success;
        } catch (const cv::Exception& e) {
            std::cerr << "OpenCV保存错误：" << e.what() << std::endl;
            return false;
        }
    }
    
    // 显示图像
    void showImage(const std::string& windowName = "Image") const {
        checkImageLoaded();
        cv::imshow(windowName, image);
        std::cout << "显示图像窗口：" << windowName << "（按任意键关闭）" << std::endl;
        cv::waitKey(0);
        cv::destroyWindow(windowName);
    }
    
    // 显示指定图像
    void showImage(const cv::Mat& img, const std::string& windowName = "Image") const {
        if (img.empty()) {
            throw ImageProcessException("无法显示空图像！");
        }
        cv::imshow(windowName, img);
        std::cout << "显示图像窗口：" << windowName << "（按任意键关闭）" << std::endl;
        cv::waitKey(0);
        cv::destroyWindow(windowName);
    }
    
    // 获取图像信息
    void printImageInfo() const {
        checkImageLoaded();
        std::cout << "\n=== 图像信息 ===" << std::endl;
        std::cout << "路径：" << imagePath << std::endl;
        std::cout << "尺寸：" << image.cols << " x " << image.rows << std::endl;
        std::cout << "通道数：" << image.channels() << std::endl;
        std::cout << "数据类型：" << image.type() << std::endl;
        std::cout << "总像素：" << image.total() << std::endl;
        std::cout << "数据大小：" << image.total() * image.elemSize() << " 字节" << std::endl;
        std::cout << "===============" << std::endl;
    }
};

// 使用示例的简单演示
int main() {
    std::cout << "=== OpenCV 装甲板灯条检测演示 ===" << std::endl << std::endl;
    
    try {
        // 创建图像处理器
        ImageProcessor processor;
        
        // 尝试加载实际的图像文件
        std::string imagePath = "../res/hero.png";  // 或其他图像路径
        
        if (processor.loadImage(imagePath)) {
            processor.printImageInfo();
            
            // 演示完整的装甲板检测流程
            std::cout << "\n=== 开始装甲板检测流程 ===" << std::endl;
            cv::Mat detectionResult = processor.processArmorPlateDetection("armor_detection");
            
            // 单独演示各个功能
            std::cout << "\n=== 演示单独功能 ===" << std::endl;
            
            // 1. 生成二值化图像
            cv::Mat binaryImage = processor.detectLightStrips(150);
            processor.saveImage(binaryImage, "step1_binary.jpg");
            
            // 2. 提取灯条特征
            std::vector<ImageProcessor::LightStripInfo> strips = processor.extractLightStripFeatures(
                binaryImage, 80, 20000, 1.8, 15.0, -45.0, 45.0);
            
            // 3. 生成可视化结果
            cv::Mat visualResult = processor.visualizeLightStrips(strips, true);
            processor.saveImage(visualResult, "step3_visualization.jpg");
            
            // 4. 测试不同的筛选参数
            std::cout << "\n=== 测试严格筛选条件 ===" << std::endl;
            std::vector<ImageProcessor::LightStripInfo> strictStrips = processor.extractLightStripFeatures(
                binaryImage, 200, 10000, 3.0, 8.0, -20.0, 20.0);
            
            cv::Mat strictResult = processor.visualizeLightStrips(strictStrips, true);
            processor.saveImage(strictResult, "strict_filtering.jpg");
            
            std::cout << "\n✓ 所有功能演示完成！" << std::endl;
            std::cout << "\n输出文件列表：" << std::endl;
            std::cout << "  - armor_detection_binary.jpg (完整流程-二值化)" << std::endl;
            std::cout << "  - armor_detection_result.jpg (完整流程-检测结果)" << std::endl;
            std::cout << "  - step1_binary.jpg (步骤1-二值化)" << std::endl;
            std::cout << "  - step3_visualization.jpg (步骤3-可视化)" << std::endl;
            std::cout << "  - strict_filtering.jpg (严格筛选结果)" << std::endl;
            
        } else {
            std::cout << "请将图像文件放置在正确路径后重新运行程序。" << std::endl;
            std::cout << "当前尝试的路径：" << imagePath << std::endl;
        }
        
    } catch (const ImageProcessException& e) {
        std::cerr << "程序异常：" << e.what() << std::endl;
        return -1;
    } catch (const std::exception& e) {
        std::cerr << "系统异常：" << e.what() << std::endl;
        return -1;
    }
    
    return 0;
}