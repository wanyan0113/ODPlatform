#!/usr/bin/env python
# -*- coding: utf-8 -*-
# @FileName  :03-Opencv叠加信息显示.py
# @Time      :2026/7/7 09:45:23
# @Author    :雨霓同学
# @Project   :ODPlatform
# @Function  :

import cv2
import time
# from polars.testing.asserts import frame  # 这个导入通常不需要，可以注释掉
from ultralytics import YOLO

if __name__ == "__main__":
    # 1. 加载训练好的 YOLOv11 模型
    model = YOLO('./train3-20250704-165500-yolo11n-best.pt')
    
    # 2. 打开摄像头 (0 通常是内置摄像头)
    cap = cv2.VideoCapture(0) # 自己打开摄像头

    frame_index = 0
    fps = 0.0
    last_time = time.time()

    while True:
        ret, frame = cap.read() # 读取摄像头的帧画面
        if not ret:
            break

        # --- 推理部分 ---
        t_start = time.time()
        # 控制点，只让模型进行推理，不显示默认结果
        results = model(frame, verbose=False) 
        t_end = time.time()
        infer_ms = (t_end - t_start) * 1000 # 计算推理耗时(毫秒)

        # --- FPS 计算 ---
        now = time.time()
        fps = 1.0 / (now - last_time)
        last_time = now
        h, w = frame.shape[:2]

        # --- 结果绘制与信息叠加 ---
        # 拿到自带标注好的图片
        annotated_frame = results[0].plot() 

        # 在图片上叠加实时信息 (FPS, 耗时, 帧索引, 分辨率)
        cv2.putText(annotated_frame, f"FPS: {fps:.2f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), thickness=2)
        
        cv2.putText(annotated_frame, f"Infer: {infer_ms:.2f} ms", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), thickness=2)
        
        cv2.putText(annotated_frame, f"Frame: {frame_index}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), thickness=2)
        
        cv2.putText(annotated_frame, f"Frame Size: {w}x{h}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), thickness=2)

        # 3. 显示窗口
        cv2.imshow("YOLO Inference", annotated_frame)

        # --- 退出逻辑 ---
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27: # 按 'q' 或 ESC 退出
            break
        frame_index += 1

    # 4. 释放资源
    cap.release()
    cv2.destroyAllWindows()