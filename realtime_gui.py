import sys
import cv2
import time
from PyQt5.QtWidgets import *
from PyQt5.QtCore import *
from PyQt5.QtGui import *
from poker_detector_realtime import RealtimePokerDetector
from math24_calculator import Math24Calculator
import numpy as np
import pyttsx3
import re

class VideoThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    cards_detected = pyqtSignal(list)
    
    def __init__(self, camera_index=0):
        super().__init__()
        self.camera_index = camera_index
        self.detector = RealtimePokerDetector()
        self.running = False
        self.cap = None
        self.conf_threshold = 0.80  # 添加置信度阈值属性

    def set_conf_threshold(self, threshold):
        """设置置信度阈值"""
        self.conf_threshold = threshold

    def start_capture(self):
        self.running = True
        self.start()
        
    def stop_capture(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.wait()
        
    def run(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        if not self.cap.isOpened():
            print("无法打开摄像头")
            return
            
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                # 检测扑克牌，使用动态置信度阈值
                detected_cards, annotated_frame = self.detector.detect_cards_frame(frame, self.conf_threshold)
                
                # 发送信号
                self.frame_ready.emit(annotated_frame)
                self.cards_detected.emit(detected_cards)
                
                # 控制帧率
                self.msleep(50)  # 约20fps
            else:
                break
                
        if self.cap:
            self.cap.release()

class RealtimeMath24GUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.calculator = Math24Calculator()
        self.video_thread = None
        self.current_detections = []
        self.last_calculation_time = 0
        self.calculation_interval = 10.0  # 10秒计算一次
        self.last_speech_result = None  # 添加语音结果缓存
        self.calculated_combinations = set()  # 添加已计算组合的缓存
        
        # 添加历史检测记录
        self.detection_history = {}  # 存储每张牌的历史检测信息
        self.history_timeout = 5.0  # 历史记录超时时间（秒）
        self.min_confidence_for_history = 0.6  # 加入历史记录的最低置信度
        
        # 初始化语音引擎
        self.init_tts()
        
        # 初始化界面
        self.init_ui()
        
    def init_ui(self):
        self.setWindowTitle('实时扑克牌24点计算器')
        self.setGeometry(100, 100, 1400, 900)
        
        # 创建中央widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # 创建布局
        layout = QHBoxLayout(central_widget)
        
        # 左侧面板 - 视频显示
        left_panel = QVBoxLayout()
        
        # 视频显示区域
        self.video_label = QLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("border: 2px solid gray")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setText("摄像头未启动")
        left_panel.addWidget(self.video_label)
        
        # 控制按钮
        button_layout = QHBoxLayout()
        
        self.start_btn = QPushButton('启动摄像头')
        self.start_btn.clicked.connect(self.start_camera)
        button_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton('停止摄像头')
        self.stop_btn.clicked.connect(self.stop_camera)
        self.stop_btn.setEnabled(False)
        button_layout.addWidget(self.stop_btn)
        
        self.calculate_btn = QPushButton('立即计算24点')
        self.calculate_btn.clicked.connect(self.manual_calculate)
        self.calculate_btn.setEnabled(False)
        button_layout.addWidget(self.calculate_btn)
        
        left_panel.addLayout(button_layout)
        
        # 设置选项
        settings_layout = QHBoxLayout()
        
        settings_layout.addWidget(QLabel('摄像头:'))
        self.camera_combo = QComboBox()
        self.camera_combo.addItems(['摄像头 0', '摄像头 1', '摄像头 2'])
        settings_layout.addWidget(self.camera_combo)
        
        settings_layout.addWidget(QLabel('自动计算间隔:'))
        self.interval_spin = QSpinBox()
        self.interval_spin.setRange(1, 30)  # 扩大范围到30秒
        self.interval_spin.setValue(10)     # 设置默认值为10秒
        self.interval_spin.setSuffix('秒')
        self.interval_spin.valueChanged.connect(self.update_interval)
        settings_layout.addWidget(self.interval_spin)
        
        # 添加置信度阈值调整控件
        settings_layout.addWidget(QLabel('置信度阈值:'))
        self.conf_threshold_spin = QDoubleSpinBox()
        self.conf_threshold_spin.setRange(0.1, 1.0)  # 范围0.1到1.0
        self.conf_threshold_spin.setValue(0.80)      # 默认值0.80
        self.conf_threshold_spin.setSingleStep(0.05) # 步长0.05
        self.conf_threshold_spin.setDecimals(2)      # 保留2位小数
        self.conf_threshold_spin.valueChanged.connect(self.update_conf_threshold)
        settings_layout.addWidget(self.conf_threshold_spin)
        
        left_panel.addLayout(settings_layout)
        
        # 添加检测模式选择
        detection_mode_layout = QHBoxLayout()
        self.realtime_only_checkbox = QCheckBox('仅使用实时检测结果')
        self.realtime_only_checkbox.setToolTip('选中后将不使用稳定检测结果，只有实时检测结果中有4张达到置信度阈值的牌才开始计算')
        self.realtime_only_checkbox.stateChanged.connect(self.update_detection_mode)
        detection_mode_layout.addWidget(self.realtime_only_checkbox)
        detection_mode_layout.addStretch()  # 添加弹性空间
        left_panel.addLayout(detection_mode_layout)
        
        # 右侧面板 - 检测结果和计算结果
        right_panel = QVBoxLayout()
        
        # 实时检测结果
        right_panel.addWidget(QLabel('实时检测结果:'))
        self.detection_text = QTextEdit()
        self.detection_text.setMaximumHeight(200)
        self.detection_text.setStyleSheet("font-family: monospace;")
        right_panel.addWidget(self.detection_text)
        
        # 稳定检测结果
        right_panel.addWidget(QLabel('稳定检测结果:'))
        self.stable_text = QTextEdit()
        self.stable_text.setMaximumHeight(150)
        self.stable_text.setStyleSheet("font-family: monospace; background-color: #f0f0f0;")
        right_panel.addWidget(self.stable_text)
        
        # 24点计算结果
        right_panel.addWidget(QLabel('24点计算结果:'))
        self.result_text = QTextEdit()
        self.result_text.setStyleSheet("font-family: monospace; background-color: #e8f5e8;")
        right_panel.addWidget(self.result_text)
        
        # 状态信息
        self.status_label = QLabel('状态: 就绪')
        self.status_label.setStyleSheet("color: blue; font-weight: bold;")
        right_panel.addWidget(self.status_label)
        
        # 添加到主布局
        layout.addLayout(left_panel, 2)
        layout.addLayout(right_panel, 1)
        
    def start_camera(self):
        camera_index = self.camera_combo.currentIndex()
        
        self.video_thread = VideoThread(camera_index)
        self.video_thread.frame_ready.connect(self.update_frame)
        self.video_thread.cards_detected.connect(self.update_detections)
        
        self.video_thread.start_capture()
        
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.calculate_btn.setEnabled(True)
        self.status_label.setText('状态: 摄像头运行中')
        self.status_label.setStyleSheet("color: green; font-weight: bold;")
        
    def stop_camera(self):
        if self.video_thread:
            self.video_thread.stop_capture()
            self.video_thread = None
            
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.calculate_btn.setEnabled(False)
        self.video_label.setText("摄像头已停止")
        self.status_label.setText('状态: 已停止')
        self.status_label.setStyleSheet("color: red; font-weight: bold;")
        
    def update_frame(self, frame):
        # 将OpenCV帧转换为QPixmap
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        
        pixmap = QPixmap.fromImage(qt_image)
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(), 
            Qt.KeepAspectRatio, 
            Qt.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)
        
    def get_card_combination_key(self, detections):
        """生成牌组合的唯一标识"""
        if len(detections) < 4:
            return None
        
        # 提取牌面值并排序，生成唯一标识
        cards = []
        for detection in detections[:4]:  # 只取前4张牌
            card_name = detection['card']
            # 提取数字部分作为牌面值
            if card_name.startswith('10'):
                value = 10
            elif card_name[0] in 'JQKA':
                value_map = {'J': 11, 'Q': 12, 'K': 13, 'A': 1}
                value = value_map[card_name[0]]
            else:
                value = int(card_name[0])
            cards.append(value)
        
        # 排序后生成字符串标识
        cards.sort()
        return tuple(cards)
    
    def update_detection_history(self, detections):
        """更新检测历史记录，严格控制数量"""
        current_time = time.time()
        
        # 清理过期的历史记录
        expired_cards = []
        for card_name, info in self.detection_history.items():
            if current_time - info['last_seen'] > self.history_timeout:
                expired_cards.append(card_name)
        
        for card_name in expired_cards:
            del self.detection_history[card_name]
        
        # 如果历史记录已经有4张牌，不再添加新的
        if len(self.detection_history) >= 4:
            # 只更新已存在的牌的信息
            for detection in detections:
                card_name = detection['card']
                confidence = detection['confidence']
                
                # 获取当前设置的置信度阈值
                current_threshold = self.conf_threshold_spin.value() if hasattr(self, 'conf_threshold_spin') else 0.80
                
                # 只更新已存在且置信度达标的牌
                if confidence >= current_threshold and card_name in self.detection_history:
                    self.detection_history[card_name]['last_seen'] = current_time
                    self.detection_history[card_name]['max_confidence'] = max(
                        self.detection_history[card_name]['max_confidence'], confidence
                    )
                    self.detection_history[card_name]['detection_count'] += 1
            return set(self.detection_history.keys())
        
        # 更新当前检测到的牌（历史记录少于4张时）
        current_cards = set()
        for detection in detections:
            card_name = detection['card']
            confidence = detection['confidence']
            
            # 获取当前设置的置信度阈值
            current_threshold = self.conf_threshold_spin.value() if hasattr(self, 'conf_threshold_spin') else 0.80
            
            # 只有置信度大于等于阈值且历史记录未满时才加入
            if confidence >= current_threshold and len(self.detection_history) < 4:
                current_cards.add(card_name)
                
                if card_name in self.detection_history:
                    # 更新现有记录
                    self.detection_history[card_name]['last_seen'] = current_time
                    self.detection_history[card_name]['max_confidence'] = max(
                        self.detection_history[card_name]['max_confidence'], confidence
                    )
                    self.detection_history[card_name]['detection_count'] += 1
                else:
                    # 添加新记录（仅当历史记录未满时）
                    if len(self.detection_history) < 4:
                        self.detection_history[card_name] = {
                            'last_seen': current_time,
                            'max_confidence': confidence,
                            'detection_count': 1,
                            'bbox': detection['bbox']
                        }
        
        return current_cards
    
    def get_stable_cards_from_history(self):
        """从历史记录中获取稳定的牌组合，最多4张"""
        current_time = time.time()
        stable_cards = []
        
        for card_name, info in self.detection_history.items():
            # 检查牌是否在有效时间内且检测次数足够
            if (current_time - info['last_seen'] <= self.history_timeout and 
                info['detection_count'] >= 1):
                
                stable_cards.append({
                    'card': card_name,
                    'confidence': info['max_confidence'],
                    'bbox': info['bbox'],
                    'last_seen': info['last_seen']
                })
        
        # 按置信度降序排序，确保选择最可靠的4张牌
        stable_cards.sort(key=lambda x: x['confidence'], reverse=True)
        
        # 严格限制为最多4张牌
        return stable_cards[:4]
    
    def clear_stable_detection_results(self):
        """清除稳定检测结果"""
        self.detection_history.clear()
        print("已清除稳定检测结果")
    
    def update_detections(self, detections):
        self.current_detections = detections
        
        # 更新检测历史（仅在非实时模式下）
        if not self.realtime_only_checkbox.isChecked():
            current_cards = self.update_detection_history(detections)
        
        # 获取稳定的牌组合（最多4张）
        stable_cards = self.get_stable_cards_from_history() if not self.realtime_only_checkbox.isChecked() else []
        
        # 更新实时检测结果显示
        self.detection_text.clear()
        if detections:
            self.detection_text.append(f"当前检测到 {len(detections)} 张牌:")
            qualified_realtime_cards = []  # 符合置信度要求的实时检测牌
            
            for i, detection in enumerate(detections):
                card = detection['card']
                confidence = detection['confidence']
                # 获取当前阈值
                current_threshold = self.conf_threshold_spin.value() if hasattr(self, 'conf_threshold_spin') else 0.80
                # 标记是否达到阈值
                status = "✓" if confidence >= current_threshold else "✗"
                self.detection_text.append(f"{i+1}. {card} ({confidence:.2f}) {status}")
                
                # 收集符合置信度要求的牌
                if confidence >= current_threshold:
                    qualified_realtime_cards.append(detection)
            
            # 仅使用实时检测模式下的计算逻辑
            if self.realtime_only_checkbox.isChecked() and len(qualified_realtime_cards) >= 4:
                # 生成当前组合的唯一标识
                current_combination = self.get_card_combination_key(qualified_realtime_cards[:4])
                current_time = time.time()
                
                # 检查是否需要计算（新组合或距离上次计算超过间隔时间）
                should_calculate = False
                
                if current_combination:
                    if (current_combination not in self.calculated_combinations or 
                        current_time - self.last_calculation_time >= self.calculation_interval):
                        should_calculate = True
                
                if should_calculate:
                    print(f"实时检测模式：检测到{len(qualified_realtime_cards)}张符合置信度的牌")
                    print(f"实时检测到4张符合置信度的牌: {[card['card'] for card in qualified_realtime_cards[:4]]}")
                    print("触发实时检测计算...")
                    
                    self.auto_calculate(qualified_realtime_cards[:4])  # 只取前4张牌
                    self.last_calculation_time = current_time
                    
                    # 记录已计算的组合
                    self.calculated_combinations.add(current_combination)
                    # 限制缓存大小
                    if len(self.calculated_combinations) > 100:
                        old_combinations = list(self.calculated_combinations)[:50]
                        for old_combo in old_combinations:
                            self.calculated_combinations.discard(old_combo)
                    
                    self.detection_text.append("\n>>> 已触发实时检测计算 <<<")
                else:
                    if current_combination in self.calculated_combinations:
                        self.detection_text.append("\n>>> 该组合已计算过，跳过 <<<")
                    else:
                        remaining_time = self.calculation_interval - (current_time - self.last_calculation_time)
                        self.detection_text.append(f"\n>>> 距离下次计算还需 {remaining_time:.1f} 秒 <<<")
                
        else:
            self.detection_text.append("当前未检测到扑克牌")
            
        # 更新稳定检测结果显示（仅在非实时模式下）
        self.stable_text.clear()
        if not self.realtime_only_checkbox.isChecked():
            if stable_cards:
                self.stable_text.append(f"稳定识别到 {len(stable_cards)} 张牌 (最多4张):")
                for i, card_info in enumerate(stable_cards):
                    card = card_info['card']
                    confidence = card_info['confidence']
                    self.stable_text.append(f"{i+1}. {card} (置信度: {confidence:.2f})")
                    
                # 当稳定检测结果达到4张牌时立即计算（移除重复检查）
                if len(stable_cards) == 4:  # 严格等于4张
                    print(f"稳定检测到4张牌: {[card['card'] for card in stable_cards]}")
                    print("触发自动计算...")
                    
                    self.auto_calculate(stable_cards)  # 每次都计算这4张牌
                    self.last_calculation_time = time.time()
                    
                    self.stable_text.append("\n>>> 已触发自动计算 <<<")
                    
                    # 计算完成后立即清除稳定检测结果
                    self.clear_stable_detection_results()
                    self.stable_text.append(">>> 计算完成，已清除稳定检测结果 <<<")
            else:
                self.stable_text.append("暂无达到置信度阈值的稳定识别结果")
        else:
            self.stable_text.append(">>> 当前使用仅实时检测模式 <<<")

    def init_tts(self):
        """初始化语音播报引擎 - 纯PowerShell版"""
        print("=== TTS引擎诊断开始 ===")
        
        # 1. 检查Windows音频服务状态
        try:
            import subprocess
            print("检查Windows音频服务...")
            result = subprocess.run(['sc', 'query', 'AudioSrv'], capture_output=True, text=True, timeout=5)
            if 'RUNNING' in result.stdout:
                print("[成功] Windows音频服务正在运行")
            else:
                print("[失败] Windows音频服务未运行")
        except Exception as e:
            print(f"音频服务检查失败: {e}")
        
        # 2. 检查音频设备
        try:
            import winsound
            print("测试系统音频设备...")
            winsound.Beep(1000, 200)
            print("[成功] 系统音频设备可用")
        except Exception as e:
            print(f"[失败] 系统音频设备测试失败: {e}")
        
        # 3. 直接使用PowerShell TTS
        try:
            import subprocess
            test_text = "Test"
            print("测试PowerShell语音...")
            
            cmd = f'powershell -Command "Add-Type -AssemblyName System.Speech; $speak = New-Object System.Speech.Synthesis.SpeechSynthesizer; $speak.Rate = 1; $speak.Volume = 100; $speak.Speak(\'{test_text}\')"'  
            
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=8)
            if result.returncode == 0:
                print("[成功] PowerShell语音可用")
                self.use_powershell_tts = True
                self.tts_disabled = False
            else:
                print(f"[失败] PowerShell语音失败: {result.stderr}")
                self.use_powershell_tts = False
                self.tts_disabled = True
        except Exception as e:
            print(f"PowerShell语音测试失败: {e}")
            self.use_powershell_tts = False
            self.tts_disabled = True
        
        print("=== TTS引擎诊断完成 ===")
        
        if self.tts_disabled:
            print("警告: PowerShell语音不可用，将跳过语音播报")
        else:
            print("TTS引擎初始化完成，继续启动程序...")

    def speak_text(self, text):
        """语音播报文本 - 纯PowerShell版（智能数学表达式处理）"""
        if getattr(self, 'tts_disabled', False):
            print(f"TTS已禁用，跳过播报: {text}")
            return
        
        if not text or not text.strip():
            print("警告: 播报文本为空")
            return
        
        text = str(text).strip()
        
        # 智能处理数学表达式
        text = self.convert_math_expression_to_speech(text)
        
        print(f"准备播报: {text}")
        
        # 直接使用PowerShell语音合成
        try:
            print("使用PowerShell语音合成...")
            import subprocess
            
            # 转义单引号并用单引号包围文本
            escaped_text = text.replace("'", "''")
            
            cmd = f'powershell -Command "Add-Type -AssemblyName System.Speech; $speak = New-Object System.Speech.Synthesis.SpeechSynthesizer; $speak.Rate = 1; $speak.Volume = 100; $speak.Speak(\'{escaped_text}\')"'

            
            print(f"执行命令: {cmd}")
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10)
            
            if result.returncode == 0:
                print(f"[成功] PowerShell语音播报成功: {text}")
            else:
                print(f"PowerShell播报失败 (返回码: {result.returncode})")
                print(f"错误输出: {result.stderr}")
                print(f"标准输出: {result.stdout}")
                
                # 备用方案：系统提示音
                try:
                    import winsound
                    print("使用系统提示音代替语音...")
                    if "无法" in text or "无解" in text:
                        winsound.MessageBeep(winsound.MB_ICONHAND)
                    else:
                        winsound.MessageBeep(winsound.MB_ICONASTERISK)
                    print("[成功] 系统提示音播放完成")
                except Exception as beep_e:
                    print(f"系统提示音也失败: {beep_e}")
                    
        except Exception as e:
            print(f"PowerShell语音合成失败: {e}")
            
            # 备用方案：系统提示音
            try:
                import winsound
                print("使用系统提示音代替语音...")
                if "无法" in text or "无解" in text:
                    winsound.MessageBeep(winsound.MB_ICONHAND)
                else:
                    winsound.MessageBeep(winsound.MB_ICONASTERISK)
                print("[成功] 系统提示音播放完成")
            except Exception as beep_e:
                print(f"系统提示音也失败: {beep_e}")
        
        print(f"语音播报处理完成: {text}")
    
    def convert_math_expression_to_speech(self, text):
        """将数学表达式智能转换为适合语音播报的文本"""
        import re
        
        # 如果不包含数学表达式，直接返回
        if '(' not in text and ')' not in text:
            # 仍然替换基本的数学符号
            text = text.replace('*', '乘')
            text = text.replace('/', '除以')
            text = text.replace('-', '减去')
            text = text.replace('+', '加')
            return text
        
        # 处理包含数学表达式的文本
        # 查找"找到解法"后面的数学表达式（移除冒号）
        match = re.search(r'找到解法(.+?)等于24', text)
        if match:
            expression = match.group(1)
            speech_expression = self.parse_math_expression(expression)
            # 替换原表达式
            text = text.replace(match.group(1), speech_expression)
        else:
            # 如果没有找到标准格式，尝试处理整个文本中的数学表达式
            text = self.parse_math_expression(text)
        
        return text
    
    def parse_math_expression(self, expression):
        """解析数学表达式并转换为自然语音"""
        import re
        
        # 替换基本运算符
        expression = expression.replace('*', '乘')
        expression = expression.replace('/', '除以')
        expression = expression.replace('+', '加')
        expression = expression.replace('-', '减去')
        
        # 智能处理括号：将括号表达式转换为自然语言
        # 例如：(6 乘 8) 减去 (8 乘 3) -> 6乘8的结果减去8乘3的结果
        
        # 处理简单的括号表达式
        def replace_parentheses(match):
            content = match.group(1).strip()
            # 如果括号内容很简单（如两个数字的运算），可以省略"的结果"
            if re.match(r'^\d+\s*[乘除以加减去]\s*\d+$', content):
                return content
            else:
                return f"{content}的结果"
        
        # 替换括号表达式
        expression = re.sub(r'\(([^)]+)\)', replace_parentheses, expression)
        
        # 处理连续的运算，使语音更自然
        # 例如："6乘8减去8乘3" 比 "6乘8的结果减去8乘3的结果" 更自然
        
        return expression

    def auto_calculate(self, stable_detections):
        """自动计算24点"""
        try:
            # 提取牌面值
            cards = []
            card_names = []
            for detection in stable_detections[:4]:  # 确保只取4张牌
                card_name = detection['card']
                card_names.append(card_name)
                
                # 提取数字部分
                if card_name.startswith('10'):
                    value = 10
                elif card_name[0] in 'JQKA':
                    value_map = {'J': 11, 'Q': 12, 'K': 13, 'A': 1}
                    value = value_map[card_name[0]]
                else:
                    value = int(card_name[0])
                cards.append(value)
            
            # 更新结果显示
            self.result_text.clear()
            self.result_text.append(f"检测到的牌: {', '.join(card_names)}")
            self.result_text.append(f"数值: {cards}")
            self.result_text.append("\n正在计算24点解法...")
            
            # 计算24点 - 使用正确的方法名
            solutions = self.calculator.calculate_24(cards)
            
            if solutions:
                self.result_text.append(f"\n找到 {len(solutions)} 个解法:")
                for i, solution in enumerate(solutions[:5]):  # 最多显示5个解法
                    self.result_text.append(f"{i+1}. {solution}")
                
                # 语音播报第一个解法
                first_solution = solutions[0]
                speech_text = self.convert_math_expression_to_speech(first_solution)
                self.result_text.append(f"\n语音播报: {speech_text}")
                self.speak_text(speech_text)
            else:
                # 无解时的处理
                no_solution_text = "无解"
                self.result_text.append(f"\n结果: {no_solution_text}")
                
                # 语音播报无解
                speech_text = f"牌 {', '.join([str(card) for card in cards])} 无解"
                self.result_text.append(f"\n语音播报: {speech_text}")
                self.speak_text(speech_text)
                
        except Exception as e:
            error_msg = f"计算出错: {str(e)}"
            self.result_text.append(f"\n{error_msg}")
            print(f"Auto calculate error: {e}")
            
            # 出错时也进行语音播报
            self.speak_text("计算出错")

    def manual_calculate(self):
        """手动计算按钮的处理函数"""
        stable_cards = self.get_stable_cards_from_history()
        if len(stable_cards) >= 4:
            self.auto_calculate(stable_cards[:4])
            # 手动计算后也清除稳定检测结果
            self.clear_stable_detection_results()
            print("手动计算完成，已清除稳定检测结果")
        else:
            print(f"当前只有 {len(stable_cards)} 张稳定识别的牌，需要至少4张才能计算")

    def update_interval(self, value):
        """更新自动计算间隔"""
        self.calculation_interval = value
        self.last_calculation_time = time.time()  # 重置计算时间
        # 清空已计算组合缓存和历史记录，允许重新计算
        self.calculated_combinations.clear()
        self.detection_history.clear()
        print(f"自动计算间隔已更新为: {value}秒")
    
    def update_conf_threshold(self, value):
        """更新置信度阈值"""
        if self.video_thread:
            self.video_thread.set_conf_threshold(value)
        
        # 清理不符合新阈值的历史记录
        cards_to_remove = []
        for card_name, info in self.detection_history.items():
            if info['max_confidence'] < value:
                cards_to_remove.append(card_name)
        
        for card_name in cards_to_remove:
            del self.detection_history[card_name]
        
        # 清空已计算组合缓存，允许重新计算
        self.calculated_combinations.clear()
        
        print(f"置信度阈值已更新为: {value:.2f}，已清理不符合要求的历史记录")

    def update_detection_mode(self, state):
        """更新检测模式"""
        if state == Qt.Checked:
            print("切换到仅使用实时检测模式")
            self.stable_text.append(">>> 已切换到仅使用实时检测模式 <<<")
            # 清除稳定检测历史和计算历史
            self.clear_stable_detection_results()
            self.calculated_combinations.clear()
            self.last_calculation_time = 0
        else:
            print("切换到稳定检测模式")
            self.stable_text.append(">>> 已切换到稳定检测模式 <<<")
            # 清除计算历史
            self.calculated_combinations.clear()
            self.last_calculation_time = 0

    def closeEvent(self, event):
        """关闭窗口时停止摄像头"""
        if self.video_thread:
            self.video_thread.stop_capture()
        event.accept()

def main():
    app = QApplication(sys.argv)
    window = RealtimeMath24GUI()
    window.show()
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()


