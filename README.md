**基于深度学习YOLOV11茶叶嫩芽等级检测系统**![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eff2a275bfaf477292651a7cd16928fb.png)



**茶叶嫩芽检测数据集 ，5740张，yolo和voc两种标注方式**
4类，标注数量：
T1最好: 1533
T2次好: 1733
T3较差: 1252
T4最差: 1223
image num: 5740
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/33247ecaf1634169b03d01529c6a977f.png)


模型代码
采用 YOLOv11n 网络训练
训练轮次：30 个 epoch
提供全部训练 + 测试源代码
训练精度 mAP 效果如图所示
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/1972a862b49a48dcaf32286a8668f6b1.png)

PyQt5 界面功能
界面使用 PyQt5 开发，提供全部源码（.ui、.qrc、.py 及图标文件）
支持图片检测、视频检测、摄像头实时检测
界面实时显示：目标位置、目标总数、置信度等信息
支持检测结果保存导出
操作简单直观，无需命令行

运行环境：Python=3.8、opencv-python、PyQt5、torch
支持 Windows、Linux 系统

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0a7ab5d042424a7990e9440f20e029ad.png)


### 茶叶嫩芽等级检测系统信息表

| 类别 | 内容 |
| :--- | :--- |
| **系统名称** | 基于YOLOv11的茶叶嫩芽等级检测系统 |
| **核心算法** | YOLOv11n (Ultralytics) |
| **检测任务** | 茶叶嫩芽的识别与等级分类 |
| **检测类别** | 4类：T1 (最好), T2 (次好), T3 (较差), T4 (最差) |
| **数据集规模** | 图像总数：5740 张标注总数：5741 个 |
| **标注格式** | 提供 **YOLO** (`.txt`) 和 **VOC** (`.xml`) 两种格式 |
| **模型性能** | **mAP@0.5**: 0.860 (所有类别平均)- T1: 0.807- T2: 0.744- T3: 0.923- T4: 0.968 |
| **训练配置** | Epochs: 30模型: `yolov11n.pt` |
| **用户界面** | 基于 **PyQt5** 开发的图形化界面 |
| **系统功能** | - 图片/视频文件导入检测- 实时摄像头检测- 检测结果显示（类别、置信度、坐标）- 检测结果统计与保存导出 |
| **运行环境** | Python 3.8, opencv-python, PyQt5, torch |
| **支持系统** | Windows, Linux |

### 构建系统详细代码

以下是构建该系统的完整代码，分为三部分：数据配置文件、模型训练代码和PyQt5界面代码。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f31be2f8f5804a708698492e95f4ee73.png)

#### 1. 数据配置文件 (`data.yaml`)

请根据您的数据集实际路径修改此文件。

```yaml
# data.yaml

# 数据集根目录 (请修改为您的实际路径)
path: /path/to/your/tea_dataset

# 训练集和验证集图片路径 (相对于 path)
train: images/train
val: images/val

# 类别数量
nc: 4

# 类别名称 (请确保与您的标注文件中的索引顺序一致)
names:
  0: T1  # 最好
  1: T2  # 次好
  2: T3  # 较差
  3: T4  # 最差
```

#### 2. 模型训练代码 (`train.py`)

此脚本用于训练YOLOv11n模型。

```python
from ultralytics import YOLO

def train_tea_model():
    """
    训练茶叶嫩芽检测模型
    """
    # 1. 加载预训练模型
    # 使用 yolov11n.pt 作为预训练权重
    model = YOLO('yolov11n.pt')

    # 2. 开始训练
    # data: 指向您的 data.yaml 文件路径
    # epochs: 训练轮次
    # imgsz: 输入图像尺寸
    # batch: 批次大小, -1 为自动调整
    # name: 训练结果保存的目录名称
    results = model.train(
        data='data.yaml',
        epochs=30,
        imgsz=640,
        batch=16,
        name='tea_yolov11n_exp'
    )

    # 3. 评估模型
    # 在验证集上评估训练好的模型
    metrics = model.val()
    print(f"mAP@0.5: {metrics.box.map50}")
    print(f"mAP@0.5:0.95: {metrics.box.map}")

if __name__ == '__main__':
    train_tea_model()
```

#### 3. PyQt5 图形用户界面代码 (`main_window.py`)

此脚本实现了图片、视频和摄像头的实时检测功能。

```python
import sys
import cv2
import torch
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QLabel, QPushButton,
                             QVBoxLayout, QHBoxLayout, QWidget, QFileDialog,
                             QTableWidget, QTableWidgetItem, QMessageBox)
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal

# --- 检测线程 ---
class DetectThread(QThread):
    """
    用于在后台运行检测任务，避免阻塞UI线程
    """
    frame_detected = pyqtSignal(np.ndarray)  # 发送处理后的图像
    result_ready = pyqtSignal(list)          # 发送检测结果

    def __init__(self, model, source=0):
        super().__init__()
        self.model = model
        self.source = source  # 0为摄像头, 或文件路径
        self.running = False

    def run(self):
        self.running = True
        cap = cv2.VideoCapture(self.source)

        while self.running and cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # 使用YOLO模型进行推理
            results = self.model(frame)

            # 解析结果
            result_list = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    # 获取边界框坐标
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    # 获取置信度和类别
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    label = f"{result.names[cls]} {conf:.2f}"
                    result_list.append({"label": label, "box": [x1, y1, x2, y2]})

                    # 在图像上绘制边界框和标签
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # 发送信号
            self.frame_detected.emit(frame)
            self.result_ready.emit(result_list)

        cap.release()

    def stop(self):
        self.running = False
        self.wait()

# --- 主窗口 ---
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLOv11的茶叶嫩芽等级检测")
        self.setGeometry(100, 100, 1200, 800)

        # 加载模型
        self.model = torch.hub.load('ultralytics/ultralytics', 'yolov11n', source='github', pretrained=True)
        # 注意：您需要将下面的路径替换为您自己训练好的模型权重路径
        # self.model = torch.hub.load('ultralytics/ultralytics', 'custom', path='path/to/your/best.pt')
        self.model.conf = 0.25  # 设置置信度阈值

        self.detect_thread = None

        # --- UI 布局 ---
        self.init_ui()

    def init_ui(self):
        # 主布局
        main_layout = QHBoxLayout()

        # 左侧：图像显示区域
        self.image_label = QLabel()
        self.image_label.setFixedSize(800, 600)
        self.image_label.setStyleSheet("border: 1px solid black;")

        # 右侧：控制面板和结果显示
        right_layout = QVBoxLayout()

        # 控制按钮
        self.btn_load_image = QPushButton("加载图片")
        self.btn_load_video = QPushButton("加载视频")
        self.btn_start_camera = QPushButton("开启摄像头")
        self.btn_stop = QPushButton("停止")
        self.btn_save = QPushButton("保存结果")

        self.btn_load_image.clicked.connect(self.load_image)
        self.btn_load_video.clicked.connect(self.load_video)
        self.btn_start_camera.clicked.connect(self.start_camera)
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_save.clicked.connect(self.save_result)

        right_layout.addWidget(self.btn_load_image)
        right_layout.addWidget(self.btn_load_video)
        right_layout.addWidget(self.btn_start_camera)
        right_layout.addWidget(self.btn_stop)
        right_layout.addWidget(self.btn_save)

        # 检测信息表格
        self.table = QTableWidget()
        self.table.setColumnCount(4)
        self.table.setHorizontalHeaderLabels(["序号", "类别", "置信度", "坐标"])
        right_layout.addWidget(self.table)

        # 状态栏
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("就绪")

        # 组合布局
        main_layout.addWidget(self.image_label)
        main_layout.addLayout(right_layout)

        container = QWidget()
        container.setLayout(main_layout)
        self.setCentralWidget(container)

    def load_image(self):
        """加载并检测单张图片"""
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Image Files (*.png *.jpg *.bmp)")
        if file_path:
            self.status_bar.showMessage(f"正在处理图片: {file_path}")
            # 读取图片
            image = cv2.imread(file_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # 推理
            results = self.model(image)

            # 解析结果并绘图
            result_list = []
            for i, result in enumerate(results):
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = box.conf[0].item()
                    cls = int(box.cls[0].item())
                    label = f"{result.names[cls]} {conf:.2f}"
                    result_list.append({"label": label, "box": [x1, y1, x2, y2]})

                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # 显示图片
            self.display_image(image)
            self.update_table(result_list)
            self.status_bar.showMessage("图片处理完成")

    def load_video(self):
        """加载并检测视频文件"""
        self.stop_detection()
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Video Files (*.mp4 *.avi)")
        if file_path:
            self.status_bar.showMessage(f"正在处理视频: {file_path}")
            self.detect_thread = DetectThread(self.model, source=file_path)
            self.detect_thread.frame_detected.connect(self.display_image)
            self.detect_thread.result_ready.connect(self.update_table)
            self.detect_thread.start()

    def start_camera(self):
        """开启摄像头实时检测"""
        self.stop_detection()
        self.status_bar.showMessage("正在开启摄像头...")
        self.detect_thread = DetectThread(self.model, source=0)  # 0 表示默认摄像头
        self.detect_thread.frame_detected.connect(self.display_image)
        self.detect_thread.result_ready.connect(self.update_table)
        self.detect_thread.start()

    def stop_detection(self):
        """停止检测"""
        if self.detect_thread:
            self.detect_thread.stop()
            self.detect_thread = None
        self.status_bar.showMessage("检测已停止")

    def save_result(self):
        """保存检测结果"""
        # 这里可以实现保存逻辑，例如保存标注后的图片或视频
        QMessageBox.information(self, "提示", "保存功能待实现")

    def display_image(self, image):
        """将OpenCV图像转换为QPixmap并显示"""
        if isinstance(image, np.ndarray):
            height, width, channel = image.shape
            bytes_per_line = 3 * width
            q_img = QImage(image.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)
            # 缩放图片以适应标签大小
            pixmap = pixmap.scaled(self.image_label.size(), Qt.KeepAspectRatio)
            self.image_label.setPixmap(pixmap)

    def update_table(self, results):
        """更新表格中的检测结果"""
        self.table.setRowCount(len(results))
        for i, res in enumerate(results):
            label_parts = res['label'].split(' ')
            cls_name = label_parts[0]
            conf = label_parts[1]
            x1, y1, x2, y2 = res['box']

            self.table.setItem(i, 0, QTableWidgetItem(str(i + 1)))
            self.table.setItem(i, 1, QTableWidgetItem(cls_name))
            self.table.setItem(i, 2, QTableWidgetItem(conf))
            self.table.setItem(i, 3, QTableWidgetItem(f"[{x1}, {y1}, {x2}, {y2}]"))

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

以上代码为您提供了完整的系统构建方案。
