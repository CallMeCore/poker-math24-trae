#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于YOLOv11的实时扑克牌识别24点计算系统
作者: AI Assistant
功能: 实时识别扑克牌并计算24点
"""

import sys
import os
import time
from realtime_gui import main

if __name__ == '__main__':
    print("=" * 60)
    print("实时扑克牌24点计算系统")
    print("基于YOLOv11深度学习模型 + 摄像头实时检测")
    print("=" * 60)
    print("功能特点:")
    print("1. 实时摄像头检测扑克牌")
    print("2. 智能稳定性检测算法")
    print("3. 自动24点计算")
    print("4. 多种解法展示")
    print("=" * 60)
    
    # 检查必要的目录
    os.makedirs('models', exist_ok=True)
    os.makedirs('images', exist_ok=True)
    
    print("正在启动GUI界面...")
    time.sleep(1)
    
    # 启动GUI
    main()