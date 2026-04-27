# SRGAN for Face Super-Resolution

基于生成对抗网络的人脸图像超分辨率重建系统，使用SRGAN架构结合感知损失、对抗损失和像素级损失，实现4倍超分辨率重建。

## 项目简介

本项目实现了基于SRGAN（Super-Resolution Generative Adversarial Network）的人脸图像超分辨率重建系统，主要特点包括：

- **SRGAN架构**：采用经典的SRGAN架构，包含生成器（Generator）和判别器（Discriminator）
- **多损失函数组合**：结合像素级损失（L1/MSE）、感知损失（VGG19特征）和对抗损失
- **CelebA数据集支持**：专门针对人脸图像优化，支持CelebA等大规模人脸数据集
- **评估指标**：提供PSNR（峰值信噪比）和SSIM（结构相似度）指标评估

## 项目结构

```
427ev04/
├── config/                 # 配置文件目录
│   ├── config.yaml        # 主配置文件
│   ├── config_parser.py   # 配置解析器
│   └── __init__.py
├── data/                   # 数据处理模块
│   ├── dataset.py         # 数据集类（CelebA）
│   ├── transforms.py      # 数据变换
│   ├── dataloader.py      # 数据加载器
│   └── __init__.py
├── models/                 # 模型模块
│   ├── generator.py       # 生成器（SRResNet架构）
│   ├── discriminator.py   # 判别器
│   ├── utils.py           # 模型工具函数
│   └── __init__.py
├── losses/                 # 损失函数模块
│   ├── pixel_loss.py      # 像素级损失
│   ├── perceptual_loss.py # 感知损失（VGG19）
│   ├── adversarial_loss.py # 对抗损失
│   ├── combined_loss.py   # 组合损失
│   └── __init__.py
├── utils/                  # 工具函数模块
│   ├── metrics.py         # 评估指标（PSNR/SSIM）
│   ├── visualization.py   # 图像可视化
│   ├── logger.py          # 日志记录
│   └── __init__.py
├── scripts/                # 脚本目录
│   ├── train.py           # 训练脚本
│   └── test.py            # 测试脚本
├── checkpoints/           # 模型检查点保存目录
├── results/               # 结果保存目录
├── logs/                  # 日志目录
├── main.py                # 主入口文件
├── requirements.txt       # 依赖列表
└── README.md
```

## 安装

### 环境要求

- Python >= 3.7
- PyTorch >= 1.9.0
- CUDA（推荐，用于GPU加速）

### 安装步骤

1. 克隆或下载项目代码
2. 创建虚拟环境（推荐）：
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

3. 安装依赖：
```bash
pip install -r requirements.txt
```

## 快速开始

### 数据准备

1. 下载CelebA数据集：
   - 访问：http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
   - 下载对齐后的人脸图像（img_align_celeba.zip）

2. 解压数据集到指定目录：
```
datasets/
└── celeba/
    └── img_align_celeba/
        ├── 000001.jpg
        ├── 000002.jpg
        └── ...
```

3. 修改配置文件 `config/config.yaml` 中的数据路径：
```yaml
data:
  data_dir: ./datasets/celeba/img_align_celeba
```

### 训练模型

使用默认配置训练：
```bash
python main.py train --config config/config.yaml
```

使用自定义参数训练：
```bash
python main.py train --config config/config.yaml --epochs 100 --batch_size 16 --lr 1e-4
```

从检查点恢复训练：
```bash
python main.py train --config config/config.yaml --resume checkpoints/latest_model.pth
```

### 测试模型

测试整个数据集：
```bash
python main.py test --config config/config.yaml --checkpoint checkpoints/best_model.pth
```

测试单张图像：
```bash
python main.py test --config config/config.yaml --checkpoint checkpoints/best_model.pth --image_path test.jpg --save_path result.png
```

## 配置说明

主要配置参数（在 `config/config.yaml` 中）：

### 数据配置
```yaml
data:
  dataset: celeba           # 数据集名称
  data_dir: ./datasets/celeba  # 数据路径
  image_size: 256           # 高分辨率图像尺寸
  scale_factor: 4           # 超分辨率放大倍数
```

### 模型配置
```yaml
model:
  generator:
    num_res_blocks: 16      # 残差块数量
    num_channels: 64         # 通道数
    num_upsamples: 2         # 上采样次数（2^2=4倍）
```

### 训练配置
```yaml
training:
  batch_size: 16            # 批次大小
  num_epochs: 100           # 训练轮数
  learning_rate: 1e-4       # 学习率
```

### 损失函数配置
```yaml
loss:
  pixel_weight: 1.0         # 像素级损失权重
  content_weight: 1.0       # 感知损失权重
  adversarial_weight: 1e-3  # 对抗损失权重
```

## 评估指标

### PSNR（峰值信噪比）
- 衡量图像之间的像素级差异
- 单位：dB（分贝）
- 数值越高表示图像质量越好
- 一般认为：
  - PSNR > 30dB：图像质量良好
  - PSNR > 35dB：图像质量优秀

### SSIM（结构相似度）
- 衡量图像的结构信息相似度
- 取值范围：[0, 1]
- 数值越接近1表示图像质量越好
- 考虑了亮度、对比度和结构信息

## 损失函数说明

### 1. 像素级损失（Pixel Loss）
- 直接比较生成图像和真实图像的像素值
- 支持L1损失和MSE损失
- 确保生成图像在像素级上接近真实图像

### 2. 感知损失（Perceptual Loss）
- 使用预训练的VGG19网络提取特征
- 比较特征空间中的差异而非像素空间
- 提升生成图像的感知质量和纹理细节

### 3. 对抗损失（Adversarial Loss）
- 基于生成对抗网络的对抗训练
- 判别器尝试区分真实图像和生成图像
- 生成器尝试生成无法被判别器区分的图像
- 提升生成图像的真实感和自然度

### 组合损失
总损失 = 像素权重 × 像素损失 + 感知权重 × 感知损失 + 对抗权重 × 对抗损失

## 硬件要求

### 推荐配置
- GPU：NVIDIA RTX 2080 Ti 或更高（11GB+显存）
- CPU：Intel i7 或 AMD Ryzen 7
- 内存：16GB+
- 存储：SSD（数据集和模型存储）

### 最低配置
- GPU：NVIDIA GTX 1060 或更高（6GB+显存）
- 或使用CPU训练（速度较慢）

## 常见问题

### 1. CUDA内存不足
- 减小批次大小（batch_size）
- 减小图像尺寸（image_size）
- 使用梯度累积

### 2. 训练不稳定
- 调整学习率
- 调整损失函数权重
- 尝试使用标签平滑

### 3. 生成图像模糊
- 增加对抗损失权重
- 增加训练轮数
- 检查数据预处理是否正确

## 参考资料

1. **SRGAN论文**：Photo-Realistic Single Image Super-Resolution Using a Generative Adversarial Network
   - 作者：Christian Ledig, Lucas Theis, Ferenc Huszar, et al.
   - 链接：https://arxiv.org/abs/1609.04802

2. **CelebA数据集**：Large-scale CelebFaces Attributes Dataset
   - 链接：http://mmlab.ie.cuhk.edu.hk/projects/CelebA.html

3. **VGG网络**：Very Deep Convolutional Networks for Large-Scale Image Recognition
   - 作者：Karen Simonyan, Andrew Zisserman
   - 链接：https://arxiv.org/abs/1409.1556

## 许可证

MIT License

## 联系方式

如有问题或建议，请提交Issue或Pull Request。
