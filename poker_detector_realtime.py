import cv2
import numpy as np
from ultralytics import YOLO
import os
import time
import urllib.request
from collections import defaultdict

class RealtimePokerDetector:
    def __init__(self, model_path='models/yolov8s_playing_cards.pt'):
        """
        初始化实时扑克牌检测器
        """
        self.model_path = model_path
        self.model_url = 'https://github.com/noorkhokhar99/Playing-Cards-Detection-with-YoloV8/raw/main/yolov8s_playing_cards.pt'
        self.model = None
        self.load_model()
        
        # 扑克牌类别映射
        self.card_classes = [
            '10C', '10D', '10H', '10S', '2C', '2D', '2H', '2S',
            '3C', '3D', '3H', '3S', '4C', '4D', '4H', '4S',
            '5C', '5D', '5H', '5S', '6C', '6D', '6H', '6S',
            '7C', '7D', '7H', '7S', '8C', '8D', '8H', '8S',
            '9C', '9D', '9H', '9S', 'AC', 'AD', 'AH', 'AS',
            'JC', 'JD', 'JH', 'JS', 'KC', 'KD', 'KH', 'KS',
            'QC', 'QD', 'QH', 'QS'
        ]
        
        # 移除所有历史记录相关变量
        # self.detection_history = []
        # self.history_size = 7
        # self.six_nine_history = defaultdict(list)
        # self.six_nine_threshold = 5

    def load_model(self):
        """
        加载专门的扑克牌检测模型
        """
        try:
            # 检查本地是否存在模型文件
            if os.path.exists(self.model_path):
                print(f"加载本地扑克牌检测模型: {self.model_path}")
                self.model = YOLO(self.model_path)
                print("扑克牌检测模型加载成功")
            else:
                print("本地模型不存在，下载专门的扑克牌检测模型...")
                # 创建models目录
                os.makedirs('models', exist_ok=True)
                
                # 下载模型文件
                print(f"正在从 {self.model_url} 下载模型...")
                urllib.request.urlretrieve(self.model_url, self.model_path)
                print("扑克牌检测模型下载完成")
                
                # 加载下载的模型
                self.model = YOLO(self.model_path)
                print("扑克牌检测模型加载成功")
                
        except Exception as e:
            print(f"模型加载失败: {e}")
            print("尝试直接从URL加载模型...")
            try:
                # 直接从URL加载模型
                self.model = YOLO(self.model_url)
                print("从URL直接加载扑克牌检测模型成功")
            except Exception as url_error:
                print(f"从URL加载模型也失败: {url_error}")
                self.model = None
                print("警告：无法加载扑克牌检测模型")
            
    # 完全移除resolve_six_nine_confusion方法
    
    def detect_cards_frame(self, frame, conf_threshold=0.80):
        """
        检测单帧图像中的扑克牌（简化版，移除所有增强功能）
        """
        if self.model is None:
            print("模型未加载，无法进行检测")
            return [], frame
            
        try:
            # 进行预测
            results = self.model(frame, conf=conf_threshold, verbose=False)
            
            detected_cards = []
            annotated_frame = frame.copy()
            
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # 获取边界框坐标
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = box.conf[0].cpu().numpy()
                        class_id = int(box.cls[0].cpu().numpy())
                        
                        # 获取类别名称
                        if hasattr(result, 'names') and class_id in result.names:
                            card_name = result.names[class_id]
                        elif class_id < len(self.card_classes):
                            card_name = self.card_classes[class_id]
                        else:
                            card_name = f"Card_{class_id}"
                            
                        detected_cards.append({
                            'card': card_name,
                            'confidence': float(confidence),
                            'bbox': [int(x1), int(y1), int(x2), int(y2)]
                        })
            
            # 移除6/9混淆解决算法调用
            # detected_cards = self.resolve_six_nine_confusion(detected_cards)
            
            # 绘制检测结果
            for detection in detected_cards:
                bbox = detection['bbox']
                card_name = detection['card']
                confidence = detection['confidence']
                
                x1, y1, x2, y2 = bbox
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # 绘制标签
                label = f"{card_name}: {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                cv2.rectangle(annotated_frame, (x1, y1-label_size[1]-10), 
                            (x1+label_size[0], y1), (0, 255, 0), -1)
                cv2.putText(annotated_frame, label, (x1, y1-5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
                        
            # 移除检测历史更新
            # self.detection_history.append(detected_cards)
            # if len(self.detection_history) > self.history_size:
            #     self.detection_history.pop(0)
                
            return detected_cards, annotated_frame
            
        except Exception as e:
            print(f"检测失败: {e}")
            return [], frame
    
    def get_stable_detections(self):
        """
        简化版：直接返回空列表（不再使用稳定检测）
        """
        return []

    def extract_card_value(self, card_name):
        """
        从扑克牌名称提取数值
        """
        if card_name.startswith('A'):
            return 1  # A可以当1或14，这里先当1
        elif card_name.startswith('J'):
            return 11
        elif card_name.startswith('Q'):
            return 12
        elif card_name.startswith('K'):
            return 13
        elif card_name.startswith('10'):
            return 10
        else:
            try:
                return int(card_name[0])
            except:
                return 0