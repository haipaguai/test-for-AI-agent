"""
高速公路车道线检测与车道划分系统

功能：
1. 检测高速公路图像上的车道线
2. 根据车道线将路面划分为多个车道
3. 确定路面瑕疵或车辆丢弃物品所在的具体车道

使用方法：
    python lane_detection.py --image <image_path> [--output <output_path>]
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import argparse
from typing import Tuple, List, Optional


class LaneDetector:
    """车道线检测器"""
    
    def __init__(self, 
                 num_lanes: int = 4,
                 min_line_length: int = 50,
                 max_line_gap: int = 20,
                 canny_low: int = 50,
                 canny_high: int = 150):
        """
        初始化车道线检测器
        
        参数:
            num_lanes: 期望的车道数量（默认4车道）
            min_line_length: 最小线段长度
            max_line_gap: 最大线段间隙
            canny_low: Canny边缘检测低阈值
            canny_high: Canny边缘检测高阈值
        """
        self.num_lanes = num_lanes
        self.min_line_length = min_line_length
        self.max_line_gap = max_line_gap
        self.canny_low = canny_low
        self.canny_high = canny_high
        
    def preprocess_image(self, image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        图像预处理：转换为灰度图并应用高斯模糊
        
        参数:
            image: 输入图像 (BGR格式)
            
        返回:
            gray: 灰度图像
            blurred: 高斯模糊后的图像
        """
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        return gray, blurred
    
    def detect_edges(self, image: np.ndarray) -> np.ndarray:
        """
        使用Canny算子进行边缘检测
        
        参数:
            image: 输入图像
            
        返回:
            edges: 边缘检测结果
        """
        edges = cv2.Canny(image, self.canny_low, self.canny_high)
        return edges
    
    def region_of_interest(self, image: np.ndarray) -> np.ndarray:
        """
        提取感兴趣区域（ROI），通常为图像下半部分
        
        参数:
            image: 输入图像
            
        返回:
            masked: ROI掩码后的图像
        """
        height, width = image.shape[:2]
        
        # 定义ROI多边形（梯形区域，聚焦于道路区域）
        roi_points = np.array([
            [(0, height),           # 左下角
             (width * 0.45, height * 0.6),  # 中上左
             (width * 0.55, height * 0.6),  # 中上右
             (width, height)]       # 右下角
        ], dtype=np.int32)
        
        if len(image.shape) == 3:
            mask = np.zeros_like(image)
            cv2.fillPoly(mask, roi_points, (255, 255, 255))
        else:
            mask = np.zeros_like(image)
            cv2.fillPoly(mask, roi_points, 255)
            
        masked = cv2.bitwise_and(image, mask)
        return masked
    
    def detect_lines(self, edges: np.ndarray) -> Tuple[List, List]:
        """
        使用霍夫变换检测直线，并分离左右车道线
        
        参数:
            edges: 边缘检测后的图像
            
        返回:
            left_lines: 左侧车道线列表
            right_lines: 右侧车道线列表
        """
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi/180,
            threshold=30,
            minLineLength=self.min_line_length,
            maxLineGap=self.max_line_gap
        )
        
        if lines is None:
            return [], []
        
        left_lines = []
        right_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            
            # 计算斜率
            if x2 - x1 == 0:
                continue
            slope = (y2 - y1) / (x2 - x1)
            
            # 根据斜率区分左右车道线
            # 在图像坐标系中，y轴向下为正
            # 左侧车道线：负斜率（从左上到右下）
            # 右侧车道线：正斜率（从右上到左下）
            if abs(slope) > 0.5:  # 过滤掉接近水平的线
                if slope < 0:
                    left_lines.append((x1, y1, x2, y2))
                else:
                    right_lines.append((x1, y1, x2, y2))
        
        return left_lines, right_lines
    
    def fit_lane_lines(self, lines: List[Tuple], height: int) -> Optional[Tuple]:
        """
        拟合车道线（使用线性回归）
        
        参数:
            lines: 车道线点列表
            height: 图像高度
            
        返回:
            line_params: 拟合的直线参数 (y1, x1, y2, x2)
        """
        if not lines:
            return None
        
        x_coords = []
        y_coords = []
        
        for x1, y1, x2, y2 in lines:
            x_coords.extend([x1, x2])
            y_coords.extend([y1, y2])
        
        if len(x_coords) < 2:
            return None
        
        # 使用多项式拟合（一次多项式，即直线）
        coeffs = np.polyfit(y_coords, x_coords, 1)
        slope = coeffs[0]
        intercept = coeffs[1]
        
        # 计算直线在图像底部和顶部的坐标
        y1 = height
        y2 = int(height * 0.6)
        x1 = int(slope * y1 + intercept)
        x2 = int(slope * y2 + intercept)
        
        # 确保坐标在图像范围内
        x1 = max(0, min(x1, width)) if 'width' in locals() else x1
        x2 = max(0, min(x2, width)) if 'width' in locals() else x2
        
        return (y1, x1, y2, x2)
    
    def draw_lane_lines(self, image: np.ndarray, 
                       left_line: Optional[Tuple], 
                       right_line: Optional[Tuple]) -> np.ndarray:
        """
        在图像上绘制车道线
        
        参数:
            image: 原始图像
            left_line: 左侧车道线参数
            right_line: 右侧车道线参数
            
        返回:
            result: 绘制了车道线的图像
        """
        result = image.copy()
        height, width = result.shape[:2]
        
        # 绘制左侧车道线（红色）
        if left_line:
            y1, x1, y2, x2 = left_line
            x1 = max(0, min(x1, width))
            x2 = max(0, min(x2, width))
            cv2.line(result, (x1, y1), (x2, y2), (0, 0, 255), 3)
        
        # 绘制右侧车道线（蓝色）
        if right_line:
            y1, x1, y2, x2 = right_line
            x1 = max(0, min(x1, width))
            x2 = max(0, min(x2, width))
            cv2.line(result, (x1, y1), (x2, y2), (255, 0, 0), 3)
        
        return result
    
    def divide_into_lanes(self, image: np.ndarray, 
                         left_line: Optional[Tuple],
                         right_line: Optional[Tuple]) -> Tuple[np.ndarray, List[np.ndarray]]:
        """
        根据车道线将道路划分为多个车道
        
        参数:
            image: 原始图像
            left_line: 最左侧车道线
            right_line: 最右侧车道线
            
        返回:
            lane_mask: 车道划分掩码
            lane_regions: 每个车道的区域掩码列表
        """
        height, width = image.shape[:2]
        
        # 创建车道划分掩码
        lane_mask = np.zeros((height, width), dtype=np.uint8)
        
        # 获取所有纵向分割线的位置
        # 如果没有检测到边界线，使用图像的左右边界
        if left_line is None:
            left_boundary_x = [0] * height
        else:
            y1, x1, y2, x2 = left_line
            left_boundary_x = np.linspace(x1, x2, height).astype(int)
        
        if right_line is None:
            right_boundary_x = [width] * height
        else:
            y1, x1, y2, x2 = right_line
            right_boundary_x = np.linspace(x1, x2, height).astype(int)
        
        # 在左右边界之间均匀划分车道
        lane_regions = []
        colors = [(0, 255, 0), (255, 255, 0), (0, 255, 255), (255, 0, 255), 
                  (128, 255, 0), (0, 128, 255), (255, 0, 128), (128, 0, 255)]
        
        for i in range(self.num_lanes):
            lane_mask_i = np.zeros((height, width), dtype=np.uint8)
            
            for y in range(height):
                # 计算当前行左右边界的x坐标
                left_x = left_boundary_x[y] if y < len(left_boundary_x) else 0
                right_x = right_boundary_x[y] if y < len(right_boundary_x) else width
                
                # 计算当前车道的左右边界
                lane_left_x = int(left_x + (right_x - left_x) * i / self.num_lanes)
                lane_right_x = int(left_x + (right_x - left_x) * (i + 1) / self.num_lanes)
                
                # 确保边界有效
                lane_left_x = max(0, min(lane_left_x, width))
                lane_right_x = max(0, min(lane_right_x, width))
                
                # 绘制车道区域
                if lane_left_x < lane_right_x:
                    cv2.line(lane_mask_i, (lane_left_x, y), (lane_right_x, y), 255, 1)
            
            lane_regions.append(lane_mask_i)
            
            # 在可视化图像上绘制车道区域（半透明）
            color = colors[i % len(colors)]
            overlay = image.copy()
            overlay[lane_mask_i > 0] = color
            alpha = 0.3
            cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
        
        return lane_mask, lane_regions
    
    def detect_objects_in_lanes(self, object_mask: np.ndarray, 
                               lane_regions: List[np.ndarray]) -> List[int]:
        """
        检测物体（瑕疵、丢弃物）位于哪个车道
        
        参数:
            object_mask: 物体检测结果的二值掩码
            lane_regions: 每个车道的区域掩码列表
            
        返回:
            lanes_with_objects: 包含物体的车道索引列表
        """
        lanes_with_objects = []
        
        for i, lane_mask in enumerate(lane_regions):
            # 计算物体与车道的重叠区域
            overlap = cv2.bitwise_and(object_mask, lane_mask)
            
            # 如果重叠区域面积超过阈值，则认为物体在该车道
            if np.sum(overlap > 0) > 50:  # 50像素作为最小检测阈值
                lanes_with_objects.append(i)
        
        return lanes_with_objects
    
    def process_image(self, image_path: str, 
                     object_mask_path: Optional[str] = None,
                     output_path: Optional[str] = None) -> dict:
        """
        处理完整流程：检测车道线、划分车道、定位物体
        
        参数:
            image_path: 输入图像路径
            object_mask_path: 可选的物体检测掩码路径
            output_path: 输出图像路径
            
        返回:
            results: 处理结果字典
        """
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"无法读取图像：{image_path}")
        
        original = image.copy()
        height, width = image.shape[:2]
        
        # 1. 图像预处理
        gray, blurred = self.preprocess_image(image)
        
        # 2. 边缘检测
        edges = self.detect_edges(blurred)
        
        # 3. 提取ROI
        edges_roi = self.region_of_interest(edges)
        
        # 4. 检测车道线
        left_lines, right_lines = self.detect_lines(edges_roi)
        
        # 5. 拟合车道线
        left_line = self.fit_lane_lines(left_lines, height)
        right_line = self.fit_lane_lines(right_lines, height)
        
        # 6. 绘制车道线
        result_with_lines = self.draw_lane_lines(original, left_line, right_line)
        
        # 7. 划分车道
        lane_mask, lane_regions = self.divide_into_lanes(
            original.copy(), left_line, right_line
        )
        
        # 8. 如果有物体掩码，检测物体所在车道
        lanes_with_objects = []
        if object_mask_path:
            object_mask = cv2.imread(object_mask_path, cv2.IMREAD_GRAYSCALE)
            if object_mask is not None:
                object_mask = cv2.resize(object_mask, (width, height))
                lanes_with_objects = self.detect_objects_in_lanes(object_mask, lane_regions)
        
        # 9. 保存结果
        if output_path:
            cv2.imwrite(output_path, result_with_lines)
            print(f"结果已保存到：{output_path}")
        
        # 准备结果
        results = {
            'original_image': original,
            'result_image': result_with_lines,
            'left_line': left_line,
            'right_line': right_line,
            'num_lanes': self.num_lanes,
            'lanes_with_objects': lanes_with_objects,
            'lane_regions': lane_regions
        }
        
        return results
    
    def visualize_results(self, results: dict, show: bool = True):
        """
        可视化处理结果
        
        参数:
            results: 处理结果字典
            show: 是否显示图像
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # 原始图像
        axes[0, 0].imshow(cv2.cvtColor(results['original_image'], cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('原始图像')
        axes[0, 0].axis('off')
        
        # 检测结果
        axes[0, 1].imshow(cv2.cvtColor(results['result_image'], cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title('车道线检测结果')
        axes[0, 1].axis('off')
        
        # 车道划分
        lane_viz = results['original_image'].copy()
        colors = [(0, 255, 0), (255, 255, 0), (0, 255, 255), (255, 0, 255)]
        for i, lane_mask in enumerate(results['lane_regions']):
            color = colors[i % len(colors)]
            lane_viz_copy = lane_viz.copy()
            lane_viz_copy[lane_mask > 0] = color
            alpha = 0.3
            cv2.addWeighted(lane_viz_copy, alpha, lane_viz, 1 - alpha, 0, lane_viz)
        
        axes[1, 0].imshow(cv2.cvtColor(lane_viz, cv2.COLOR_BGR2RGB))
        axes[1, 0].set_title(f'车道划分（共{results["num_lanes"]}个车道）')
        axes[1, 0].axis('off')
        
        # 物体位置信息
        info_text = f"检测到物体的车道："
        if results['lanes_with_objects']:
            info_text += ", ".join([f"车道{i+1}" for i in results['lanes_with_objects']])
        else:
            info_text += "无"
        
        axes[1, 1].text(0.5, 0.5, info_text, ha='center', va='center', fontsize=16)
        axes[1, 1].set_title('物体位置分析')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        
        if show:
            plt.show()
        
        return fig


def create_sample_object_mask(image_path: str, output_path: str):
    """
    创建一个示例的物体检测掩码（用于演示）
    
    参数:
        image_path: 原始图像路径
        output_path: 输出掩码路径
    """
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    height, width = image.shape[:2]
    
    # 创建一个简单的掩码（模拟检测到的物体）
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # 在图像中间偏下位置添加一个矩形区域（模拟路面瑕疵或丢弃物）
    x1, y1 = int(width * 0.4), int(height * 0.75)
    x2, y2 = int(width * 0.5), int(height * 0.85)
    cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    
    cv2.imwrite(output_path, mask)
    print(f"示例物体掩码已保存到：{output_path}")
    
    return mask


def main():
    parser = argparse.ArgumentParser(description='高速公路车道线检测与车道划分系统')
    parser.add_argument('--image', type=str, required=True, help='输入图像路径')
    parser.add_argument('--object-mask', type=str, default=None, help='物体检测掩码路径（可选）')
    parser.add_argument('--output', type=str, default='result.jpg', help='输出图像路径')
    parser.add_argument('--num-lanes', type=int, default=4, help='车道数量')
    parser.add_argument('--create-sample-mask', action='store_true', help='创建示例物体掩码')
    parser.add_argument('--no-show', action='store_true', help='不显示结果图像')
    
    args = parser.parse_args()
    
    # 创建检测器
    detector = LaneDetector(num_lanes=args.num_lanes)
    
    # 如果需要创建示例掩码
    if args.create_sample_mask:
        sample_mask_path = 'sample_object_mask.png'
        create_sample_object_mask(args.image, sample_mask_path)
        args.object_mask = sample_mask_path
    
    try:
        # 处理图像
        results = detector.process_image(
            args.image,
            object_mask_path=args.object_mask,
            output_path=args.output
        )
        
        # 打印结果
        print("\n" + "="*50)
        print("车道线检测结果")
        print("="*50)
        print(f"车道数量：{args.num_lanes}")
        
        if results['left_line']:
            print(f"左侧车道线：y1={results['left_line'][0]}, x1={results['left_line'][1]}, "
                  f"y2={results['left_line'][2]}, x2={results['left_line'][3]}")
        else:
            print("未检测到左侧车道线")
        
        if results['right_line']:
            print(f"右侧车道线：y1={results['right_line'][0]}, x1={results['right_line'][1]}, "
                  f"y2={results['right_line'][2]}, x2={results['right_line'][3]}")
        else:
            print("未检测到右侧车道线")
        
        if results['lanes_with_objects']:
            print(f"\n检测到物体位于以下车道：", end="")
            for lane_idx in results['lanes_with_objects']:
                print(f" 车道{lane_idx + 1}", end="")
            print()
        else:
            print("\n未在车道上检测到物体")
        
        print("="*50)
        
        # 可视化结果
        if not args.no_show:
            detector.visualize_results(results, show=True)
        
    except Exception as e:
        print(f"处理图像时出错：{e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()
