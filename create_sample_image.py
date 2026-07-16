"""
创建示例高速公路图像用于测试车道线检测系统
"""

import cv2
import numpy as np


def create_sample_highway_image(width=1280, height=720):
    """
    创建一个模拟的高速公路图像
    
    参数:
        width: 图像宽度
        height: 图像高度
        
    返回:
        image: 生成的高速公路图像
    """
    # 创建背景（天空和道路）
    image = np.zeros((height, width, 3), dtype=np.uint8)
    
    # 天空部分（上半部分，渐变蓝色）
    for y in range(int(height * 0.4)):
        blue_value = int(200 - (y / (height * 0.4)) * 50)
        image[y:int(y+1), :] = [blue_value, 150, 100]  # BGR格式
    
    # 道路部分（下半部分，灰色）
    road_start_y = int(height * 0.4)
    for y in range(road_start_y, height):
        # 道路颜色渐变（远处较暗，近处较亮）
        gray_value = int(80 + ((y - road_start_y) / (height - road_start_y)) * 60)
        image[y, :] = [gray_value, gray_value, gray_value]
    
    # 绘制地平线
    cv2.line(image, (0, road_start_y), (width, road_start_y), (150, 180, 120), 2)
    
    # 计算消失点（vanishing point）
    vanishing_x = width // 2
    vanishing_y = road_start_y
    
    # 绘制车道线（白色虚线）
    num_lanes = 4
    lane_width = width // num_lanes
    
    for i in range(1, num_lanes):
        # 计算车道线在底部和消失点的x坐标
        bottom_x = i * lane_width
        top_x = vanishing_x
        
        # 绘制虚线
        line_length = 40
        gap_length = 30
        
        for y in range(height, road_start_y, -1):
            # 计算当前y位置对应的x坐标（透视效果）
            t = (y - road_start_y) / (height - road_start_y)
            current_x = int(top_x + (bottom_x - top_x) * t)
            
            # 计算线段宽度（近宽远窄）
            line_thickness = max(1, int(3 * t))
            
            # 判断是否应该绘制实线部分
            segment_pos = (height - y) % (line_length + gap_length)
            
            if segment_pos < line_length:
                # 绘制线段
                x1 = current_x - line_thickness
                x2 = current_x + line_thickness
                y1 = y
                y2 = min(y + line_length, height)
                
                cv2.rectangle(image, (x1, y1), (x2, y2), (255, 255, 255), -1)
    
    # 绘制道路边缘线（实线，黄色）
    edge_positions = [0.05, 0.95]  # 左右边缘的位置比例
    
    for edge_ratio in edge_positions:
        bottom_x = int(width * edge_ratio)
        
        for y in range(road_start_y, height):
            t = (y - road_start_y) / (height - road_start_y)
            current_x = int(vanishing_x + (bottom_x - vanishing_x) * t)
            line_thickness = max(2, int(4 * t))
            
            x1 = current_x - line_thickness
            x2 = current_x + line_thickness
            
            color = (0, 200, 255)  # 黄色（BGR）
            cv2.rectangle(image, (x1, y), (x2, y + 3), color, -1)
    
    # 添加一些路面瑕疵（模拟需要检测的目标）
    # 瑕疵1：在第二个车道上的一个黑色斑块
    flaw1_x = int(width * 0.35)
    flaw1_y = int(height * 0.75)
    cv2.circle(image, (flaw1_x, flaw1_y), 15, (30, 30, 30), -1)
    
    # 瑕疵2：在第三个车道上的一个矩形物体
    flaw2_x1 = int(width * 0.55)
    flaw2_y1 = int(height * 0.8)
    cv2.rectangle(image, (flaw2_x1, flaw2_y1), 
                  (flaw2_x1 + 25, flaw2_y1 + 20), (50, 50, 50), -1)
    
    # 瑕疵3：在第一个车道上的一个小物体
    flaw3_x = int(width * 0.15)
    flaw3_y = int(height * 0.85)
    cv2.circle(image, (flaw3_x, flaw3_y), 8, (40, 40, 40), -1)
    
    # 添加一些噪声使图像更真实
    noise = np.random.normal(0, 5, image.shape).astype(np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return image


def create_object_mask(image_path, output_path):
    """
    根据已知的瑕疵位置创建物体掩码
    
    参数:
        image_path: 原始图像路径（用于获取尺寸）
        output_path: 输出掩码路径
    """
    image = cv2.imread(image_path)
    if image is None:
        print(f"无法读取图像：{image_path}")
        return False
    
    height, width = image.shape[:2]
    
    # 创建空白掩码
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # 根据已知的瑕疵位置创建掩码区域
    # 瑕疵1位置
    flaw1_x, flaw1_y = int(width * 0.35), int(height * 0.75)
    cv2.circle(mask, (flaw1_x, flaw1_y), 20, 255, -1)
    
    # 瑕疵2位置
    flaw2_x1, flaw2_y1 = int(width * 0.55), int(height * 0.8)
    cv2.rectangle(mask, (flaw2_x1, flaw2_y1), 
                  (flaw2_x1 + 30, flaw2_y1 + 25), 255, -1)
    
    # 瑕疵3位置
    flaw3_x, flaw3_y = int(width * 0.15), int(height * 0.85)
    cv2.circle(mask, (flaw3_x, flaw3_y), 12, 255, -1)
    
    # 保存掩码
    cv2.imwrite(output_path, mask)
    print(f"物体掩码已保存到：{output_path}")
    
    return True


if __name__ == '__main__':
    # 创建示例高速公路图像
    print("正在创建示例高速公路图像...")
    highway_image = create_sample_highway_image(1280, 720)
    
    # 保存图像
    image_path = 'sample_highway.jpg'
    cv2.imwrite(image_path, highway_image)
    print(f"示例高速公路图像已保存到：{image_path}")
    
    # 创建对应的物体掩码
    mask_path = 'sample_object_mask.png'
    create_object_mask(image_path, mask_path)
    
    print("\n文件已生成：")
    print(f"  - {image_path} (高速公路图像)")
    print(f"  - {mask_path} (物体掩码)")
    print("\n现在可以运行以下命令测试车道线检测系统：")
    print(f"  python lane_detection.py --image {image_path} --object-mask {mask_path} --create-sample-mask")
