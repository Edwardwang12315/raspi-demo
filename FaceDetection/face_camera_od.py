import cv2
import time
import numpy as np
from picamera2 import Picamera2
from pathlib import Path

def realtime_face_detect(cam_id=0, max_side=640, padding=0.05):
    # 1) 打开摄像头
    picam2 = Picamera2()    # 树莓派摄像头
    config = picam2.create_preview_configuration(main={"format": "RGB888", "size": (640, 480)})
    picam2.configure(config)
    picam2.start()

    # 2) 加载 Haar 级联模型（推荐用 cv2.data.haarcascades 的路径）
    # cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    cascade_path = Path(__file__).parent / "model" / "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(str(cascade_path))
    if face_cascade.empty():
        raise FileNotFoundError(f"Failed to load cascade: {cascade_path}")

    # 3) 循环读取帧
    prev_t = time.time()
    while True:
        frame = picam2.capture_array()
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        h0, w0 = frame.shape[:2]

        # 4) 为了速度：等比例缩放到 max_side
        scale = min(1.0, max_side / max(h0, w0))
        if scale < 1.0:
            small = cv2.resize(frame, (int(w0 * scale), int(h0 * scale)),
                               interpolation=cv2.INTER_LINEAR)
        else:
            small = frame

        # 5) 灰度 + 检测
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=7,
            minSize=(60, 60)
        )

        # 6) 画框：把小图坐标映射回原图
        for (x, y, w, h) in faces:
            x = int(x / scale); y = int(y / scale)
            w = int(w / scale); h = int(h / scale)

            dw = int(w * padding); dh = int(h * padding)
            x1 = max(0, x - dw)
            y1 = max(0, y - dh)
            x2 = min(w0, x + w + 2 * dw)
            y2 = min(h0, y + h + 2 * dh)

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

        # 7) 显示 FPS（可选）
        now = time.time()
        fps = 1.0 / max(1e-6, (now - prev_t))
        prev_t = now
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)

        cv2.imshow("Face Detection (Haar)", frame)

        # 按 q 退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    picam2.stop()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    realtime_face_detect(cam_id=0)
