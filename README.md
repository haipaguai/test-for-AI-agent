# 高速公路车道线检测与车道划分系统

## 功能概述

本系统用于检测高速公路图像上的车道线，并根据车道线将路面划分为多个车道，从而确定路面瑕疵或车辆丢弃物品所在的具体车道。

### 主要功能

1. **车道线检测**：使用Canny边缘检测和霍夫变换检测高速公路上的车道线
2. **车道划分**：根据检测到的车道线将道路划分为指定数量的车道
3. **物体定位**：确定路面瑕疵、丢弃物等目标位于哪个车道
4. **可视化展示**：生成包含车道线、车道划分和物体位置信息的可视化结果

## 安装依赖

```bash
pip install opencv-python numpy matplotlib scikit-learn scikit-image
```

## 使用方法

### 基本用法

```bash
python lane_detection.py --image <图像路径> [--output <输出路径>] [--num-lanes <车道数>]
```

### 完整参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--image` | 输入的高速公路图像路径（必需） | - |
| `--object-mask` | 物体检测掩码路径（可选） | None |
| `--output` | 输出结果图像路径 | result.jpg |
| `--num-lanes` | 车道数量 | 4 |
| `--create-sample-mask` | 创建示例物体掩码 | False |
| `--no-show` | 不显示结果图像（仅保存） | False |

### 使用示例

#### 1. 基本车道线检测

```bash
python lane_detection.py --image highway.jpg --output result.jpg
```

#### 2. 检测车道线上的物体位置

```bash
python lane_detection.py --image highway.jpg --object-mask objects.png --output result.jpg
```

#### 3. 指定车道数量并创建示例掩码

```bash
python lane_detection.py --image highway.jpg --num-lanes 6 --create-sample-mask
```

#### 4. 批量处理（无显示模式）

```bash
python lane_detection.py --image highway.jpg --no-show
```

## 生成测试数据

系统提供了生成示例高速公路图像的脚本：

```bash
python create_sample_image.py
```

这将生成：
- `sample_highway.jpg` - 模拟的高速公路图像（包含3个路面瑕疵）
- `sample_object_mask.png` - 对应的物体位置掩码

然后可以运行测试：

```bash
python lane_detection.py --image sample_highway.jpg --object-mask sample_object_mask.png --no-show
```

## 输出说明

### 控制台输出

系统会输出以下信息：
- 检测到的左侧和右侧车道线坐标
- 检测到物体所在的车道编号

示例输出：
```
==================================================
车道线检测结果
==================================================
车道数量：4
左侧车道线：y1=720, x1=51, y2=432, x2=587
右侧车道线：y1=720, x1=1213, y2=432, x2=828

检测到物体位于以下车道： 车道1 车道3
==================================================
```

### 图像输出

输出的结果图像包含：
- 红色线条：左侧车道边界
- 蓝色线条：右侧车道边界
- 半透明彩色区域：各个车道的划分

## 技术实现

### 核心算法

1. **图像预处理**
   - 灰度转换
   - 高斯模糊去噪

2. **边缘检测**
   - Canny算子提取边缘

3. **ROI提取**
   - 梯形区域选择，聚焦道路区域

4. **车道线检测**
   - 概率霍夫变换（HoughLinesP）检测直线
   - 根据斜率区分左右车道线

5. **车道线拟合**
   - 多项式拟合（一次多项式）优化车道线

6. **车道划分**
   - 在左右边界之间均匀划分车道
   - 为每个车道生成独立的掩码

7. **物体定位**
   - 计算物体掩码与车道掩码的重叠区域
   - 根据重叠面积判断物体所在车道

### 类结构

- `LaneDetector`: 主要的车道线检测器类
  - `preprocess_image()`: 图像预处理
  - `detect_edges()`: 边缘检测
  - `region_of_interest()`: ROI提取
  - `detect_lines()`: 车道线检测
  - `fit_lane_lines()`: 车道线拟合
  - `draw_lane_lines()`: 绘制车道线
  - `divide_into_lanes()`: 车道划分
  - `detect_objects_in_lanes()`: 物体定位
  - `process_image()`: 完整处理流程
  - `visualize_results()`: 结果可视化

## 注意事项

1. **图像质量**：确保输入图像清晰，车道线可见
2. **光照条件**：强烈光照或阴影可能影响检测效果
3. **车道数量**：根据实际道路情况调整`--num-lanes`参数
4. **ROI调整**：对于不同视角的图像，可能需要调整ROI区域
5. **物体掩码**：物体掩码应为二值图像（白色表示物体，黑色表示背景）

## 扩展应用

本系统可以与其他计算机视觉任务结合：

1. **路面瑕疵检测**：结合裂缝、坑洼检测算法
2. **垃圾检测**：结合目标检测模型（如YOLO）识别丢弃物
3. **车辆追踪**：确定车辆在哪个车道行驶
4. **交通监控**：实时监测车道占用情况

## 文件结构

```
/workspace/
├── lane_detection.py      # 主程序：车道线检测与车道划分
├── create_sample_image.py # 辅助脚本：生成测试图像
├── README.md              # 说明文档
├── sample_highway.jpg     # 示例图像（生成）
├── sample_object_mask.png # 示例掩码（生成）
└── result.jpg             # 检测结果（生成）
```

## 许可证

本项目仅供学习和研究使用。
