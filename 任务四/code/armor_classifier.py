"""
装甲板分类深度学习系统
====================

基于PyTorch和ResNet3架构的8类装甲板分类系统
支持：1-5、基地、哨兵、前哨战 共8个类别

作者：GitHub Copilot
日期：2024年9月13日
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as transforms
import torchvision.models as models

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import random
from sklearn.metrics import confusion_matrix, classification_report
from tqdm import tqdm
import json
import time

# 设置随机种子确保可重复性
def set_seed(seed=42):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

# 全局配置
class Config:
    """配置类"""
    # 数据路径
    data_root = "../data/armor_8c_new"
    
    # 类别信息
    class_names = ['1', '2', '3', '4', '5', 'base', 'outpost', 'sentry']
    num_classes = len(class_names)
    
    # 训练参数
    batch_size = 32
    num_epochs = 30
    learning_rate = 0.001
    weight_decay = 1e-4
    
    # 数据分割比例
    train_ratio = 0.7
    test_ratio = 0.3
    
    # 图像参数
    img_size = 16
    
    # 设备配置
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 保存路径
    model_save_path = "armor_classifier_resnet3.pth"
    results_save_path = "training_results.json"

print(f"配置信息:")
print(f"- 数据根目录: {Config.data_root}")
print(f"- 类别数量: {Config.num_classes}")
print(f"- 类别名称: {Config.class_names}")
print(f"- 训练设备: {Config.device}")
print(f"- 图像尺寸: {Config.img_size}×{Config.img_size}")
print(f"- 批次大小: {Config.batch_size}")
print(f"- 学习率: {Config.learning_rate}")
print()

class ArmorDataset(Dataset):
    """装甲板数据集类"""
    
    def __init__(self, data_root, transform=None, class_names=None):
        """
        初始化数据集
        
        Args:
            data_root: 数据根目录
            transform: 图像变换
            class_names: 类别名称列表
        """
        self.data_root = data_root
        self.transform = transform
        self.class_names = class_names if class_names else Config.class_names
        
        # 创建类别到索引的映射
        self.class_to_idx = {cls_name: idx for idx, cls_name in enumerate(self.class_names)}
        
        # 加载所有图像路径和标签
        self.samples = []
        self._load_samples()
        
        print(f"数据集加载完成:")
        print(f"- 总样本数: {len(self.samples)}")
        for cls_name in self.class_names:
            count = sum(1 for _, label in self.samples if label == self.class_to_idx[cls_name])
            print(f"- {cls_name}: {count} 张图像")
    
    def _load_samples(self):
        """加载所有样本路径和标签"""
        for class_name in self.class_names:
            class_dir = os.path.join(self.data_root, class_name)
            if not os.path.exists(class_dir):
                print(f"警告: 类别目录不存在 {class_dir}")
                continue
            
            class_idx = self.class_to_idx[class_name]
            
            # 获取该类别下的所有图像文件
            for filename in os.listdir(class_dir):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    img_path = os.path.join(class_dir, filename)
                    self.samples.append((img_path, class_idx))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """获取单个样本"""
        img_path, label = self.samples[idx]
        
        # 加载图像
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"警告: 无法加载图像 {img_path}: {e}")
            # 返回一个默认的黑色图像
            image = Image.new('RGB', (Config.img_size, Config.img_size), (0, 0, 0))
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_weights(self):
        """计算类别权重用于处理类别不平衡"""
        class_counts = [0] * len(self.class_names)
        for _, label in self.samples:
            class_counts[label] += 1
        
        # 计算权重（逆频率）
        total_samples = len(self.samples)
        weights = [total_samples / (len(self.class_names) * count) for count in class_counts]
        
        return torch.FloatTensor(weights)

def get_transforms():
    """获取数据变换"""
    # 训练时的数据增强
    train_transforms = transforms.Compose([
        transforms.Resize((Config.img_size, Config.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 测试时的变换（无增强）
    test_transforms = transforms.Compose([
        transforms.Resize((Config.img_size, Config.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transforms, test_transforms

class BasicBlock(nn.Module):
    """基础残差块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        # 快捷连接
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out

class ResNet3(nn.Module):
    """超轻量化的ResNet3模型 - 只有3层"""
    
    def __init__(self, num_classes=8):
        """
        初始化ResNet3
        
        Args:
            num_classes: 分类数量
        """
        super(ResNet3, self).__init__()
        
        # 初始卷积层 - 针对16x16优化
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        # 移除MaxPool以保持更多细节信息
        
        # 只有3个残差层
        self.layer1 = BasicBlock(16, 16, stride=1)    # 第1层: 16x16 -> 16x16
        self.layer2 = BasicBlock(16, 32, stride=2)    # 第2层: 16x16 -> 8x8
        self.layer3 = BasicBlock(32, 32, stride=2)   # 第3层: 8x8 -> 4x4

        # 全局平均池化
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(32, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )
        
        # 初始化权重
        self._initialize_weights()
    
    def _initialize_weights(self):
        """初始化模型权重"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # 初始特征提取 - 针对16x16优化
        x = F.relu(self.bn1(self.conv1(x)))  # 16x16 -> 16x16
        
        # 3个残差层
        x = self.layer1(x)  # 第1层: 16x16 -> 16x16
        x = self.layer2(x)  # 第2层: 16x16 -> 8x8 
        x = self.layer3(x)  # 第3层: 8x8 -> 4x4
        
        # 全局平均池化: 4x4 -> 1x1
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        
        # 分类
        x = self.classifier(x)
        return x
    
    def count_parameters(self):
        """计算模型参数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_data_loaders():
    """创建数据加载器"""
    print("创建数据加载器...")
    
    # 获取变换
    train_transforms, test_transforms = get_transforms()
    
    # 创建完整数据集
    full_dataset = ArmorDataset(Config.data_root, transform=train_transforms)
    
    # 计算分割大小
    total_size = len(full_dataset)
    train_size = int(Config.train_ratio * total_size)
    test_size = total_size - train_size
    
    print(f"数据集分割:")
    print(f"- 训练集: {train_size} 张图像 ({Config.train_ratio*100:.1f}%)")
    print(f"- 测试集: {test_size} 张图像 ({Config.test_ratio*100:.1f}%)")
    
    # 随机分割数据集
    train_dataset, test_dataset = random_split(
        full_dataset, 
        [train_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # 为测试集设置不同的变换
    test_dataset.dataset.transform = test_transforms
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=Config.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 获取类别权重
    class_weights = full_dataset.get_class_weights()
    
    return train_loader, test_loader, class_weights

def train_model(model, train_loader, test_loader, class_weights):
    """训练模型"""
    print("开始训练模型...")
    
    # 将类别权重移到设备上
    class_weights = class_weights.to(Config.device)
    
    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=Config.learning_rate, weight_decay=Config.weight_decay)
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=5
    )
    
    # 记录训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_loss': [],
        'test_acc': [],
        'lr': []
    }
    
    best_acc = 0.0
    best_epoch = 0
    
    print(f"开始训练 {Config.num_epochs} 个epoch...")
    print("-" * 60)
    
    for epoch in range(Config.num_epochs):
        start_time = time.time()
        
        # 训练阶段
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{Config.num_epochs} [Train]')
        for batch_idx, (images, labels) in enumerate(train_pbar):
            images, labels = images.to(Config.device), labels.to(Config.device)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            # 更新进度条
            train_pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100*train_correct/train_total:.2f}%'
            })
        
        # 计算训练指标
        train_loss_avg = train_loss / len(train_loader)
        train_acc = 100 * train_correct / train_total
        
        # 验证阶段
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            test_pbar = tqdm(test_loader, desc=f'Epoch {epoch+1}/{Config.num_epochs} [Test]')
            for images, labels in test_pbar:
                images, labels = images.to(Config.device), labels.to(Config.device)
                
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                test_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
                
                test_pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Acc': f'{100*test_correct/test_total:.2f}%'
                })
        
        # 计算测试指标
        test_loss_avg = test_loss / len(test_loader)
        test_acc = 100 * test_correct / test_total
        
        # 学习率调度
        scheduler.step(test_acc)
        current_lr = optimizer.param_groups[0]['lr']
        
        # 记录历史
        history['train_loss'].append(train_loss_avg)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss_avg)
        history['test_acc'].append(test_acc)
        history['lr'].append(current_lr)
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            best_epoch = epoch + 1
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'class_names': Config.class_names
            }, Config.model_save_path)
        
        # 打印epoch总结
        epoch_time = time.time() - start_time
        print(f'Epoch {epoch+1:3d}/{Config.num_epochs} | '
              f'Train Loss: {train_loss_avg:.4f} | Train Acc: {train_acc:.2f}% | '
              f'Test Loss: {test_loss_avg:.4f} | Test Acc: {test_acc:.2f}% | '
              f'LR: {current_lr:.6f} | Time: {epoch_time:.1f}s')
        
        # 早停检查
        if epoch - best_epoch + 1 >= 20:  # 20个epoch没有改善就停止
            print(f"早停触发！最佳准确率: {best_acc:.2f}% (Epoch {best_epoch})")
            break
    
    print("-" * 60)
    print(f"训练完成！")
    print(f"最佳测试准确率: {best_acc:.2f}% (Epoch {best_epoch})")
    print(f"模型已保存至: {Config.model_save_path}")
    
    return history, best_acc

def evaluate_model(model, test_loader):
    """评估模型"""
    print("评估模型性能...")
    
    model.eval()
    all_predictions = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="评估进度"):
            images, labels = images.to(Config.device), labels.to(Config.device)
            
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # 计算准确率
    accuracy = 100 * sum(p == l for p, l in zip(all_predictions, all_labels)) / len(all_labels)
    
    # 生成分类报告
    report = classification_report(
        all_labels, all_predictions,
        target_names=Config.class_names,
        output_dict=True
    )
    
    # 生成混淆矩阵
    cm = confusion_matrix(all_labels, all_predictions)
    
    print(f"最终测试准确率: {accuracy:.2f}%")
    print("\n分类报告:")
    print(classification_report(all_labels, all_predictions, target_names=Config.class_names))
    
    return accuracy, report, cm, all_predictions, all_labels

def plot_training_curves(history):
    """绘制训练曲线"""
    print("绘制训练曲线...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 损失曲线
    axes[0, 0].plot(history['train_loss'], label='训练损失', color='blue', linewidth=2)
    axes[0, 0].plot(history['test_loss'], label='测试损失', color='red', linewidth=2)
    axes[0, 0].set_title('损失曲线', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 准确率曲线
    axes[0, 1].plot(history['train_acc'], label='训练准确率', color='blue', linewidth=2)
    axes[0, 1].plot(history['test_acc'], label='测试准确率', color='red', linewidth=2)
    axes[0, 1].set_title('准确率曲线', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Accuracy (%)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 学习率曲线
    axes[1, 0].plot(history['lr'], label='学习率', color='green', linewidth=2)
    axes[1, 0].set_title('学习率曲线', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Learning Rate')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_yscale('log')
    
    # 训练效果对比
    epochs = range(1, len(history['train_acc']) + 1)
    axes[1, 1].plot(epochs, history['train_acc'], 'b-', label='训练准确率', linewidth=2)
    axes[1, 1].plot(epochs, history['test_acc'], 'r-', label='测试准确率', linewidth=2)
    axes[1, 1].fill_between(epochs, history['train_acc'], history['test_acc'], alpha=0.2)
    axes[1, 1].set_title('训练 vs 测试准确率', fontsize=14, fontweight='bold')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Accuracy (%)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("训练曲线已保存为: training_curves.png")

def plot_confusion_matrix(cm, class_names):
    """绘制混淆矩阵"""
    print("绘制混淆矩阵...")
    
    plt.figure(figsize=(10, 8))
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 计算百分比
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    
    # 绘制热力图
    sns.heatmap(cm_percent, 
                annot=True, 
                fmt='.1f', 
                cmap='Blues',
                xticklabels=class_names,
                yticklabels=class_names,
                cbar_kws={'label': '百分比 (%)'})
    
    plt.title('混淆矩阵 (%)', fontsize=16, fontweight='bold')
    plt.xlabel('预测标签', fontsize=12)
    plt.ylabel('真实标签', fontsize=12)
    plt.xticks(rotation=45)
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("混淆矩阵已保存为: confusion_matrix.png")

def save_results(history, report, accuracy):
    """保存训练结果"""
    results = {
        'config': {
            'num_classes': Config.num_classes,
            'class_names': Config.class_names,
            'batch_size': Config.batch_size,
            'num_epochs': len(history['train_acc']),
            'learning_rate': Config.learning_rate,
            'img_size': Config.img_size
        },
        'training_history': history,
        'final_accuracy': accuracy,
        'classification_report': report,
        'model_path': Config.model_save_path
    }
    
    with open(Config.results_save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"训练结果已保存至: {Config.results_save_path}")

def main():
    """主函数"""
    print("=" * 60)
    print("装甲板分类深度学习系统")
    print("=" * 60)
    
    # 创建数据加载器
    train_loader, test_loader, class_weights = create_data_loaders()
    
    # 创建模型
    print(f"\n创建超轻量化ResNet3模型...")
    model = ResNet3(num_classes=Config.num_classes)
    model = model.to(Config.device)
    
    # 打印模型信息
    total_params = model.count_parameters()
    print(f"模型参数量: {total_params:,} ({total_params/1e6:.1f}M)")
    
    # 训练模型
    print(f"\n开始训练...")
    history, best_acc = train_model(model, train_loader, test_loader, class_weights)
    
    # 加载最佳模型进行评估
    print(f"\n加载最佳模型进行最终评估...")
    checkpoint = torch.load(Config.model_save_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # 评估模型
    accuracy, report, cm, predictions, labels = evaluate_model(model, test_loader)
    
    # 绘制结果
    plot_training_curves(history)
    plot_confusion_matrix(cm, Config.class_names)
    
    # 保存结果
    save_results(history, report, accuracy)
    
    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最终测试准确率: {accuracy:.2f}%")
    print(f"模型保存路径: {Config.model_save_path}")
    print("=" * 60)

if __name__ == "__main__":
    main()
