# -*- coding: utf-8 -*-
"""
ThermalFusion - 熱顯像與可見光影像融合工具
支援 RTSP 串流對齊 + 相機標定
"""
import sys
import os
import threading
import cv2
import numpy as np
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QTabWidget,
    QVBoxLayout, QHBoxLayout, QGridLayout,
    QLabel, QPushButton, QLineEdit,
    QGroupBox, QTableWidget, QTableWidgetItem, QHeaderView,
    QFileDialog, QMessageBox, QSlider, QSplitter, QSizePolicy
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont, QColor, QPainter

VISIBLE_URL_DEFAULT = 'rtsp://192.168.10.200/live1'
THERMAL_URL_DEFAULT = 'rtsp://192.168.10.200/live2'
FONT                = 'Microsoft JhengHei'


def ConvertCvToPixmap(cv_img: np.ndarray) -> QPixmap:
    '''將 OpenCV BGR 影像轉換為 QPixmap，供 QLabel 顯示'''
    rgb  = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    qimg = QImage(rgb.data.tobytes(), w, h, w * 3, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)


def OpenRtspCapture(url: str) -> cv2.VideoCapture:
    '''開啟 RTSP 串流並設定最小 buffer 以降低延遲'''
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


# ─────────────────────────────────────────────
# 單一相機讀取器：持續清空 buffer，只保留最新幀
# ─────────────────────────────────────────────
class CameraReader:
    '''
    *
    *  @author  Toby
    *
    *  @date    2026/04/13
    *
    *  @brief   ( 獨立執行緒持續從 RTSP 讀取影格，確保取出的永遠是最新幀 )
    *
    *  @note    使用 daemon thread，主程式結束時自動終止
    *
    '''

    def __init__(self, url: str) -> None:
        self.url      = url
        self._frame   = None                                        # 最新影格快取
        self._lock    = threading.Lock()
        self._running = False
        self._thread  = threading.Thread(target=self._RunReadLoop, daemon=True)

    def Start(self) -> None:
        '''啟動讀取執行緒'''
        self._running = True
        self._thread.start()

    def Stop(self) -> None:
        '''停止讀取執行緒並等待結束'''
        self._running = False
        self._thread.join(timeout=2)

    def GetLatestFrame(self) -> np.ndarray | None:
        '''取得最新影格的副本；尚未收到任何幀時回傳 None'''
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def GetResolution(self) -> tuple[int, int] | None:
        '''取得影像解析度 (width, height)；尚未收到任何幀時回傳 None'''
        with self._lock:
            if self._frame is None:
                return None
            h, w = self._frame.shape[:2]
            return (w, h)

    def IsReady(self) -> bool:
        '''是否已收到至少一幀'''
        with self._lock:
            return self._frame is not None

    def _RunReadLoop(self) -> None:
        '''持續讀取影格的內部迴圈，連線失敗時自動重試'''
        cap = OpenRtspCapture(self.url)
        while self._running:
            if not cap.isOpened():
                cap.open(self.url)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                threading.Event().wait(0.5)     # 等待 0.5 秒後重試
                continue
            ret, frame = cap.read()
            if ret:
                with self._lock:
                    self._frame = frame
        cap.release()


# ─────────────────────────────────────────────
# 串流組合執行緒
# ─────────────────────────────────────────────
class StreamThread(QThread):
    '''
    *
    *  @author  Toby
    *
    *  @date    2026/04/13
    *
    *  @brief   ( 從兩個 CameraReader 各取最新幀並組合後 emit，控制顯示幀率 )
    *
    *  @note    顯示幀率固定約 30fps，讀取幀率由 CameraReader 各自全速處理
    *
    '''

    FrameReady          = pyqtSignal(object, object)        # 每次組合完新的可見光與熱顯像幀後發出
    StatusChanged       = pyqtSignal(str)                   # 連線狀態文字改變時發出
    ThermalSizeDetected = pyqtSignal(int, int)              # 熱顯像解析度偵測完成時發出，夾帶 (width, height)

    def __init__(self) -> None:
        super().__init__()
        self.visible_url  = ''
        self.thermal_url  = ''
        self.H            = None                    # Homography 矩陣
        self._running     = False
        self._reader_v    = None                    # 可見光讀取器
        self._reader_t    = None                    # 熱顯像讀取器

    def Configure(self, visible_url: str, thermal_url: str, H: np.ndarray | None = None) -> None:
        '''設定兩路 RTSP URL 與 Homography 矩陣'''
        self.visible_url = visible_url
        self.thermal_url = thermal_url
        self.H           = H

    def SetHomography(self, H: np.ndarray) -> None:
        '''即時更新 Homography 矩陣（串流中可呼叫）'''
        self.H = H

    def run(self) -> None:
        '''執行緒主體：啟動讀取器，等待第一幀後持續 emit 最新組合幀'''
        self._running  = True
        self._reader_v = CameraReader(self.visible_url)
        self._reader_t = CameraReader(self.thermal_url)
        self._reader_v.Start()
        self._reader_t.Start()

        self.StatusChanged.emit('連線中...')

        # 等待兩路都收到第一幀
        while self._running and not (self._reader_v.IsReady() and self._reader_t.IsReady()):
            self.msleep(100)

        if not self._running:
            return

        # 從熱顯像第一幀偵測實際解析度並通知 UI
        thermal_size = self._reader_t.GetResolution()
        if thermal_size is not None:
            self.ThermalSizeDetected.emit(thermal_size[0], thermal_size[1])

        self.StatusChanged.emit('串流中...')

        while self._running:
            frame_v = self._reader_v.GetLatestFrame()
            frame_t = self._reader_t.GetLatestFrame()
            if frame_v is not None and frame_t is not None:
                self.FrameReady.emit(frame_v, frame_t)
            self.msleep(33)     # 約 30fps 顯示率

        self._reader_v.Stop()
        self._reader_t.Stop()
        self.StatusChanged.emit('已停止')

    def Stop(self) -> None:
        '''停止串流執行緒'''
        self._running = False
        self.wait(3000)


# ─────────────────────────────────────────────
# 可點擊圖片畫布（標定用）
# ─────────────────────────────────────────────
class ImageCanvas(QLabel):
    '''
    *
    *  @author  Toby
    *
    *  @date    2026/04/13
    *
    *  @brief   ( 可顯示 OpenCV 影像並接受滑鼠點擊的 QLabel，用於標定對應點 )
    *
    *  @note    點擊座標會自動換算回原始影像座標後 emit
    *
    '''

    PointClicked = pyqtSignal(int, int)     # 使用者在圖片上點擊後發出，夾帶原始影像座標 (x, y)

    def __init__(self, hint_text: str = '請載入圖片', dot_bgr: tuple = (0, 0, 255)) -> None:
        super().__init__(hint_text)
        self.setMinimumSize(580, 420)
        self.setAlignment(Qt.AlignCenter)
        self.setFont(QFont(FONT, 11))
        self.setStyleSheet('color: #666; background: #2a2a2a; border: 1px solid #555;')

        self.cv_image  = None               # 原始 OpenCV 影像
        self.dot_bgr   = dot_bgr            # 標記點顏色（BGR）
        self.points    = []                 # 已標記的影像座標清單
        self.active    = False              # 是否允許點擊
        self._scale    = 1.0               # 當前顯示縮放比例
        self._offset   = (0, 0)            # 影像顯示在畫布上的偏移量

        self.setCursor(Qt.CrossCursor)

    def LoadImage(self, cv_img: np.ndarray) -> None:
        '''載入並顯示 OpenCV 影像，同時清除所有已標記點'''
        self.cv_image = cv_img
        self.points.clear()
        self.RefreshDisplay()

    def AddPoint(self, x: int, y: int) -> None:
        '''新增一個標記點（影像座標）並更新顯示'''
        self.points.append((x, y))
        self.RefreshDisplay()

    def RemoveLastPoint(self) -> None:
        '''移除最後一個標記點並更新顯示'''
        if self.points:
            self.points.pop()
            self.RefreshDisplay()

    def ClearPoints(self) -> None:
        '''清除所有標記點並更新顯示'''
        self.points.clear()
        self.RefreshDisplay()

    def RefreshDisplay(self) -> None:
        '''重新渲染影像與標記點到畫布上'''
        if self.cv_image is None:
            return

        lw, lh   = max(self.width(), 1), max(self.height(), 1)
        h, w     = self.cv_image.shape[:2]
        scale    = min(lw / w, lh / h)
        nw, nh   = int(w * scale), int(h * scale)
        ox, oy   = (lw - nw) // 2, (lh - nh) // 2

        self._scale  = scale
        self._offset = (ox, oy)

        # 繪製標記點到影像副本上
        draw = self.cv_image.copy()
        for i, (px, py) in enumerate(self.points):
            cv2.circle(draw, (px, py), 7, self.dot_bgr, -1)
            cv2.circle(draw, (px, py), 7, (255, 255, 255), 1)
            cv2.putText(draw, str(i + 1), (px + 9, py - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, self.dot_bgr, 2)

        rgb     = cv2.cvtColor(draw, cv2.COLOR_BGR2RGB)
        qimg    = QImage(rgb.data.tobytes(), w, h, w * 3, QImage.Format_RGB888)
        pixmap  = QPixmap.fromImage(qimg).scaled(nw, nh, Qt.KeepAspectRatio, Qt.SmoothTransformation)

        # 建立與畫布同尺寸的底圖，將縮放後影像繪製到正中央
        full = QPixmap(lw, lh)
        full.fill(QColor('#2a2a2a'))
        p = QPainter(full)
        p.drawPixmap(ox, oy, pixmap)
        p.end()
        self.setPixmap(full)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.RefreshDisplay()

    def mousePressEvent(self, event) -> None:
        '''將畫布點擊座標換算為原始影像座標後 emit'''
        if not self.active or self.cv_image is None:
            return
        if event.button() == Qt.LeftButton:
            ox, oy = self._offset
            ix     = int((event.x() - ox) / self._scale)
            iy     = int((event.y() - oy) / self._scale)
            h, w   = self.cv_image.shape[:2]
            if 0 <= ix < w and 0 <= iy < h:
                self.PointClicked.emit(ix, iy)


# ─────────────────────────────────────────────
# 標定頁籤
# ─────────────────────────────────────────────
class CalibrationTab(QWidget):

    HomographySaved = pyqtSignal(str)       # Homography 儲存成功後發出，夾帶儲存路徑

    def __init__(self) -> None:
        super().__init__()
        self.current_target = 'visible'     # 目前等待點擊的影像：'visible' 或 'thermal'
        self.visible_pts    = []            # 可見光對應點清單
        self.thermal_pts    = []            # 熱顯像對應點清單
        self.InitUI()

    def InitUI(self) -> None:
        '''建立標定頁籤的所有 UI 元件並連接 Signal'''
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # 圖片區（左可見光 / 右熱顯像）
        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(self._CreateVisibleGroup())
        splitter.addWidget(self._CreateThermalGroup())
        layout.addWidget(splitter, stretch=3)

        # 狀態提示列
        self.StatusLabel = QLabel('請先載入兩張圖片')
        self.StatusLabel.setFont(QFont(FONT, 10))
        self.StatusLabel.setStyleSheet('color: #aaa; padding: 4px;')
        layout.addWidget(self.StatusLabel)

        # 對應點列表
        layout.addWidget(self._CreatePointsTableGroup())

        # 操作按鈕列
        layout.addLayout(self._CreateActionButtonRow())

        self._UpdateCanvasActiveState()

    def _CreateVisibleGroup(self) -> QGroupBox:
        '''建立可見光圖片區塊'''
        group  = QGroupBox('可見光（點紅點）')
        group.setFont(QFont(FONT, 10, QFont.Bold))
        layout = QVBoxLayout(group)

        self.VisibleCanvas = ImageCanvas('請載入可見光圖片', dot_bgr=(0, 0, 255))
        self.VisibleCanvas.PointClicked.connect(self.OnVisiblePointClicked)
        layout.addWidget(self.VisibleCanvas)

        btn = QPushButton('載入可見光圖片')
        btn.setFont(QFont(FONT, 10))
        btn.clicked.connect(self.LoadVisibleImage)
        layout.addWidget(btn)
        return group

    def _CreateThermalGroup(self) -> QGroupBox:
        '''建立熱顯像圖片區塊'''
        group  = QGroupBox('熱顯像（點綠點）')
        group.setFont(QFont(FONT, 10, QFont.Bold))
        layout = QVBoxLayout(group)

        self.ThermalCanvas = ImageCanvas('請載入熱顯像圖片', dot_bgr=(0, 255, 0))
        self.ThermalCanvas.PointClicked.connect(self.OnThermalPointClicked)
        layout.addWidget(self.ThermalCanvas)

        btn = QPushButton('載入熱顯像圖片')
        btn.setFont(QFont(FONT, 10))
        btn.clicked.connect(self.LoadThermalImage)
        layout.addWidget(btn)
        return group

    def _CreatePointsTableGroup(self) -> QGroupBox:
        '''建立對應點列表區塊'''
        group  = QGroupBox('對應點列表')
        group.setFont(QFont(FONT, 10))
        layout = QVBoxLayout(group)

        self.PointsTable = QTableWidget(0, 5)
        self.PointsTable.setHorizontalHeaderLabels(
            ['組號', '可見光 X', '可見光 Y', '熱顯像 X', '熱顯像 Y'])
        self.PointsTable.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.PointsTable.horizontalHeader().setFont(QFont(FONT, 9, QFont.Bold))
        self.PointsTable.setFont(QFont(FONT, 9))
        self.PointsTable.setMaximumHeight(140)
        self.PointsTable.setEditTriggers(QTableWidget.NoEditTriggers)
        layout.addWidget(self.PointsTable)
        return group

    def _CreateActionButtonRow(self) -> QHBoxLayout:
        '''建立撤銷、清除、計算儲存按鈕列'''
        row = QHBoxLayout()

        btn_undo = QPushButton('撤銷上一組')
        btn_undo.setFont(QFont(FONT, 10))
        btn_undo.clicked.connect(self.UndoLastPoint)

        btn_clear = QPushButton('清除全部')
        btn_clear.setFont(QFont(FONT, 10))
        btn_clear.clicked.connect(self.ClearAllPoints)

        self.ComputeBtn = QPushButton('計算並儲存 Homography')
        self.ComputeBtn.setFont(QFont(FONT, 10, QFont.Bold))
        self.ComputeBtn.setEnabled(False)
        self.ComputeBtn.setStyleSheet(
            'QPushButton { background:#1a6b1a; color:white; padding:6px 18px; border-radius:4px; }'
            'QPushButton:disabled { background:#2d2d2d; color:#555; }'
            'QPushButton:hover:!disabled { background:#237023; }')
        self.ComputeBtn.clicked.connect(self.ComputeAndSaveHomography)

        row.addWidget(btn_undo)
        row.addWidget(btn_clear)
        row.addStretch()
        row.addWidget(self.ComputeBtn)
        return row

    def LoadVisibleImage(self) -> None:
        '''開啟檔案對話框，載入可見光圖片'''
        path, _ = QFileDialog.getOpenFileName(
            self, '選擇可見光圖片', '',
            '圖片 (*.jpg *.jpeg *.png *.bmp);;所有檔案 (*.*)')
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            QMessageBox.critical(self, '錯誤', f'無法讀取：{path}')
            return
        self.ClearAllPoints()
        self.VisibleCanvas.LoadImage(img)
        self.UpdateStatusLabel()

    def LoadThermalImage(self) -> None:
        '''開啟檔案對話框，載入熱顯像圖片'''
        path, _ = QFileDialog.getOpenFileName(
            self, '選擇熱顯像圖片', '',
            '圖片 (*.jpg *.jpeg *.png *.bmp);;所有檔案 (*.*)')
        if not path:
            return
        img = cv2.imread(path)
        if img is None:
            QMessageBox.critical(self, '錯誤', f'無法讀取：{path}')
            return
        self.ClearAllPoints()
        self.ThermalCanvas.LoadImage(img)
        self.UpdateStatusLabel()

    def OnVisiblePointClicked(self, x: int, y: int) -> None:
        '''接收可見光畫布的點擊，記錄座標並切換至熱顯像等待狀態'''
        if self.current_target != 'visible':
            return
        self.visible_pts.append((x, y))
        self.VisibleCanvas.AddPoint(x, y)
        self.current_target = 'thermal'
        self._UpdateCanvasActiveState()
        self.UpdateStatusLabel()

    def OnThermalPointClicked(self, x: int, y: int) -> None:
        '''接收熱顯像畫布的點擊，完成一組對應點並切換回可見光等待狀態'''
        if self.current_target != 'thermal':
            return
        self.thermal_pts.append((x, y))
        self.ThermalCanvas.AddPoint(x, y)
        self._AppendTableRow(len(self.thermal_pts), self.visible_pts[-1], (x, y))
        self.current_target = 'visible'
        self._UpdateCanvasActiveState()
        self.UpdateStatusLabel()

    def _AppendTableRow(self, n: int, vp: tuple, tp: tuple) -> None:
        '''在對應點列表末尾新增一列'''
        row = self.PointsTable.rowCount()
        self.PointsTable.insertRow(row)
        for col, val in enumerate([n, vp[0], vp[1], tp[0], tp[1]]):
            item = QTableWidgetItem(str(val))
            item.setTextAlignment(Qt.AlignCenter)
            self.PointsTable.setItem(row, col, item)

    def UndoLastPoint(self) -> None:
        '''撤銷最後一組（或半組）對應點'''
        if self.current_target == 'visible' and self.thermal_pts:
            # 撤銷已完成的最後一整組
            self.thermal_pts.pop()
            self.visible_pts.pop()
            self.ThermalCanvas.RemoveLastPoint()
            self.VisibleCanvas.RemoveLastPoint()
            if self.PointsTable.rowCount() > 0:
                self.PointsTable.removeRow(self.PointsTable.rowCount() - 1)
        elif self.current_target == 'thermal' and self.visible_pts:
            # 撤銷已點的可見光半組
            self.visible_pts.pop()
            self.VisibleCanvas.RemoveLastPoint()
            self.current_target = 'visible'
        self._UpdateCanvasActiveState()
        self.UpdateStatusLabel()

    def ClearAllPoints(self) -> None:
        '''清除所有對應點與列表'''
        self.visible_pts.clear()
        self.thermal_pts.clear()
        self.current_target = 'visible'
        self.VisibleCanvas.ClearPoints()
        self.ThermalCanvas.ClearPoints()
        self.PointsTable.setRowCount(0)
        self._UpdateCanvasActiveState()
        self.UpdateStatusLabel()

    def _UpdateCanvasActiveState(self) -> None:
        '''根據當前等待目標更新兩個畫布的可點擊狀態'''
        self.VisibleCanvas.active = (
            self.current_target == 'visible' and self.VisibleCanvas.cv_image is not None)
        self.ThermalCanvas.active = (
            self.current_target == 'thermal' and self.ThermalCanvas.cv_image is not None)

    def UpdateStatusLabel(self) -> None:
        '''根據目前狀態更新底部提示文字與計算按鈕的啟用狀態'''
        pairs = len(self.thermal_pts)
        v_ok  = self.VisibleCanvas.cv_image is not None
        t_ok  = self.ThermalCanvas.cv_image is not None

        if not v_ok or not t_ok:
            self.StatusLabel.setText('請先載入兩張圖片')
            self.StatusLabel.setStyleSheet('color: #aaa; padding: 4px;')
        elif self.current_target == 'visible':
            self.StatusLabel.setText(f'已有 {pairs} 組對應點  ─  請點擊 [可見光] 上的特徵點')
            self.StatusLabel.setStyleSheet('color: #ff9999; padding: 4px; font-weight: bold;')
        else:
            self.StatusLabel.setText(f'第 {pairs + 1} 組（已點可見光）─  請點擊 [熱顯像] 上的對應點')
            self.StatusLabel.setStyleSheet('color: #99ff99; padding: 4px; font-weight: bold;')

        self.ComputeBtn.setEnabled(pairs >= 4)

    def ComputeAndSaveHomography(self) -> None:
        '''
        *
        *  @author  Toby
        *
        *  @date    2026/04/13
        *
        *  @fn      def ComputeAndSaveHomography(self) -> None
        *
        *  @brief   ( 用 RANSAC 計算 Homography 矩陣，儲存為 .npy，並顯示預覽 )
        *
        *  @param   無（使用 self.visible_pts / self.thermal_pts）
        *
        *  @return  None
        *
        *  @note    至少需要 4 組對應點；點的分佈太集中可能導致計算失敗
        *
        '''
        n = len(self.thermal_pts)
        if n < 4:
            QMessageBox.warning(self, '警告', '至少需要 4 組對應點')
            return

        src = np.float32(self.visible_pts[:n])
        dst = np.float32(self.thermal_pts[:n])
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
        if H is None:
            QMessageBox.critical(self, '錯誤', '計算失敗，對應點分佈可能太集中，請重新標定')
            return
        inliers = int(mask.sum()) if mask is not None else n

        path, _ = QFileDialog.getSaveFileName(
            self, '儲存 Homography', 'homography.npy', 'NumPy 檔案 (*.npy)')
        if not path:
            return

        np.save(path, H)
        self.HomographySaved.emit(path)

        # 顯示對齊預覽
        th_img      = self.ThermalCanvas.cv_image
        h_th, w_th  = th_img.shape[:2]
        warped      = cv2.warpPerspective(self.VisibleCanvas.cv_image, H, (w_th, h_th))
        preview     = np.hstack([warped, th_img])
        cv2.imshow('Preview: Aligned Visible | Thermal  (press any key to close)', preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

        QMessageBox.information(self, '完成',
            f'儲存成功：{path}\n使用 {n} 組點，內點數 {inliers}/{n}')


# ─────────────────────────────────────────────
# 串流頁籤
# ─────────────────────────────────────────────
class StreamTab(QWidget):

    def __init__(self) -> None:
        super().__init__()
        self.H             = None       # Homography 矩陣
        self.mode          = 's'       # 顯示模式：s=並排 o=疊加 t=熱顯 v=可見光
        self.alpha         = 0.5       # 疊加模式透明度
        self.thermal_w     = None      # 熱顯像實際寬度（連線後自動偵測）
        self.thermal_h     = None      # 熱顯像實際高度（連線後自動偵測）

        self.StreamWorker = StreamThread()
        self.StreamWorker.FrameReady.connect(self.OnFrameReady)
        self.StreamWorker.StatusChanged.connect(self.OnStreamStatusChanged)
        self.StreamWorker.ThermalSizeDetected.connect(self.OnThermalSizeDetected)

        self.InitUI()
        self.TryLoadHomography('homography.npy')

    def InitUI(self) -> None:
        '''建立串流頁籤的所有 UI 元件並連接 Signal'''
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        layout.addWidget(self._CreateSettingsGroup())
        layout.addLayout(self._CreateControlRow())
        layout.addLayout(self._CreateAlphaSliderRow())

        # 狀態列
        self.StatusLabel = QLabel('就緒')
        self.StatusLabel.setFont(QFont(FONT, 9))
        self.StatusLabel.setStyleSheet('color: #aaa; padding: 2px 4px;')
        layout.addWidget(self.StatusLabel)

        # 影像顯示區
        self.VideoLabel = QLabel('尚未開始串流')
        self.VideoLabel.setAlignment(Qt.AlignCenter)
        self.VideoLabel.setFont(QFont(FONT, 12))
        self.VideoLabel.setStyleSheet('background:#1a1a1a; color:#555; border:1px solid #444;')
        self.VideoLabel.setMinimumHeight(380)
        self.VideoLabel.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        layout.addWidget(self.VideoLabel, stretch=1)

    def _CreateSettingsGroup(self) -> QGroupBox:
        '''建立 RTSP URL 與 Homography 設定區塊'''
        group  = QGroupBox('連線設定')
        group.setFont(QFont(FONT, 10))
        grid   = QGridLayout(group)

        grid.addWidget(self._MakeLabel('可見光 RTSP:'), 0, 0)
        self.VisibleUrlInput = QLineEdit(VISIBLE_URL_DEFAULT)
        self.VisibleUrlInput.setFont(QFont(FONT, 10))
        grid.addWidget(self.VisibleUrlInput, 0, 1)

        grid.addWidget(self._MakeLabel('熱顯像 RTSP:'), 1, 0)
        self.ThermalUrlInput = QLineEdit(THERMAL_URL_DEFAULT)
        self.ThermalUrlInput.setFont(QFont(FONT, 10))
        grid.addWidget(self.ThermalUrlInput, 1, 1)

        grid.addWidget(self._MakeLabel('Homography 檔案:'), 2, 0)
        h_row = QHBoxLayout()
        self.HomographyPathInput = QLineEdit('homography.npy')
        self.HomographyPathInput.setFont(QFont(FONT, 10))
        btn_browse = QPushButton('瀏覽')
        btn_browse.setFont(QFont(FONT, 10))
        btn_browse.setFixedWidth(70)
        btn_browse.clicked.connect(self.BrowseHomographyFile)
        h_row.addWidget(self.HomographyPathInput)
        h_row.addWidget(btn_browse)
        grid.addLayout(h_row, 2, 1)
        return group

    def _CreateControlRow(self) -> QHBoxLayout:
        '''建立開始/停止串流與顯示模式切換按鈕列'''
        row = QHBoxLayout()

        self.StartBtn = QPushButton('開始串流')
        self.StartBtn.setFont(QFont(FONT, 10, QFont.Bold))
        self.StartBtn.setStyleSheet(
            'QPushButton { background:#1a6b1a; color:white; padding:6px 18px; border-radius:4px; }'
            'QPushButton:hover { background:#237023; }')
        self.StartBtn.clicked.connect(self.StartStream)

        self.StopBtn = QPushButton('停止串流')
        self.StopBtn.setFont(QFont(FONT, 10))
        self.StopBtn.setEnabled(False)
        self.StopBtn.setStyleSheet(
            'QPushButton { background:#6b1a1a; color:white; padding:6px 18px; border-radius:4px; }'
            'QPushButton:disabled { background:#2d2d2d; color:#555; }'
            'QPushButton:hover:!disabled { background:#802020; }')
        self.StopBtn.clicked.connect(self.StopStream)

        row.addWidget(self.StartBtn)
        row.addWidget(self.StopBtn)
        row.addSpacing(24)
        row.addWidget(self._MakeLabel('顯示模式:'))

        self.mode_btns = {}
        for key, text in [('s', '並排'), ('o', '疊加'), ('t', '熱顯像'), ('v', '可見光')]:
            btn = QPushButton(text)
            btn.setFont(QFont(FONT, 10))
            btn.setCheckable(True)
            btn.setChecked(key == 's')
            btn.clicked.connect(lambda _, k=key: self.SetDisplayMode(k))
            btn.setStyleSheet(
                'QPushButton { padding:5px 12px; border-radius:4px; }'
                'QPushButton:checked { background:#2a5a8a; color:white; }')
            self.mode_btns[key] = btn
            row.addWidget(btn)

        row.addStretch()
        return row

    def _CreateAlphaSliderRow(self) -> QHBoxLayout:
        '''建立疊加透明度滑桿列'''
        row = QHBoxLayout()
        row.addWidget(self._MakeLabel('疊加透明度:'))
        self.AlphaSlider = QSlider(Qt.Horizontal)
        self.AlphaSlider.setRange(0, 100)
        self.AlphaSlider.setValue(50)
        self.AlphaSlider.setFixedWidth(180)
        self.AlphaSlider.valueChanged.connect(lambda v: setattr(self, 'alpha', v / 100))
        row.addWidget(self.AlphaSlider)
        row.addStretch()
        return row

    def _MakeLabel(self, text: str) -> QLabel:
        '''建立套用統一字型的 QLabel'''
        lbl = QLabel(text)
        lbl.setFont(QFont(FONT, 10))
        return lbl

    def TryLoadHomography(self, path: str) -> None:
        '''嘗試從指定路徑載入 Homography 矩陣，成功時更新 UI'''
        if os.path.exists(path):
            self.H = np.load(path)
            self.HomographyPathInput.setText(path)
            self.OnStreamStatusChanged(f'已載入 Homography: {path}')

    def BrowseHomographyFile(self) -> None:
        '''開啟檔案對話框選擇 Homography 檔案'''
        path, _ = QFileDialog.getOpenFileName(
            self, '選擇 Homography 檔案', '',
            'NumPy 檔案 (*.npy);;所有檔案 (*.*)')
        if path:
            self.TryLoadHomography(path)

    def SetDisplayMode(self, mode: str) -> None:
        '''切換顯示模式並更新模式按鈕選取狀態'''
        self.mode = mode
        for k, btn in self.mode_btns.items():
            btn.setChecked(k == mode)

    def StartStream(self) -> None:
        '''載入 Homography 後啟動串流執行緒'''
        self.TryLoadHomography(self.HomographyPathInput.text().strip())
        if self.H is None:
            reply = QMessageBox.question(
                self, '未載入 Homography',
                '尚未載入 Homography，畫面將無法對齊。\n是否繼續？',
                QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.No:
                return

        self.StreamWorker.Configure(
            self.VisibleUrlInput.text().strip(),
            self.ThermalUrlInput.text().strip(),
            self.H)
        self.StreamWorker.start()
        self.StartBtn.setEnabled(False)
        self.StopBtn.setEnabled(True)

    def StopStream(self) -> None:
        '''停止串流執行緒並恢復按鈕狀態'''
        self.StreamWorker.Stop()
        self.StartBtn.setEnabled(True)
        self.StopBtn.setEnabled(False)

    def OnFrameReady(self, frame_v: np.ndarray, frame_t: np.ndarray) -> None:
        '''
        *
        *  @author  Toby
        *
        *  @date    2026/04/13
        *
        *  @fn      def OnFrameReady(self, frame_v, frame_t) -> None
        *
        *  @brief   ( 接收最新影格，套用 Homography 後依顯示模式組合並更新畫面 )
        *
        *  @param   frame_v - 可見光原始影格（BGR numpy array）
        *           frame_t - 熱顯像原始影格（BGR numpy array）
        *
        *  @return  None
        *
        *  @note    無 Homography 時改用 resize 直接縮放可見光影格
        *
        '''
        # 將可見光投影變換至熱顯像視野（使用動態偵測的解析度）
        th_h, th_w = frame_t.shape[:2]     # 直接從當前幀取得熱顯像實際尺寸
        if self.H is not None:
            warped = cv2.warpPerspective(frame_v, self.H, (th_w, th_h))
        else:
            warped = cv2.resize(frame_v, (th_w, th_h))

        # 依模式組合顯示影像
        if self.mode == 's':
            display = np.hstack([warped, frame_t])
        elif self.mode == 'o':
            thermal_color = cv2.applyColorMap(
                cv2.cvtColor(frame_t, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)
            display = cv2.addWeighted(warped, 1 - self.alpha, thermal_color, self.alpha, 0)
        elif self.mode == 't':
            display = frame_t
        else:
            display = warped

        # 縮放至 VideoLabel 尺寸後顯示
        lw, lh   = max(self.VideoLabel.width(), 1), max(self.VideoLabel.height(), 1)
        h, w     = display.shape[:2]
        scale    = min(lw / w, lh / h)
        scaled   = cv2.resize(display, (int(w * scale), int(h * scale)))
        self.VideoLabel.setPixmap(ConvertCvToPixmap(scaled))

    def OnThermalSizeDetected(self, w: int, h: int) -> None:
        '''接收熱顯像實際解析度並快取，後續 warpPerspective 使用'''
        self.thermal_w = w
        self.thermal_h = h
        self.OnStreamStatusChanged(f'串流中...  熱顯像解析度：{w} x {h}')

    def OnStreamStatusChanged(self, msg: str) -> None:
        '''更新串流狀態列文字'''
        self.StatusLabel.setText(msg)

    def UpdateHomography(self, path: str) -> None:
        '''由標定頁籤通知更新 Homography（標定完成後自動呼叫）'''
        self.TryLoadHomography(path)
        if self.StreamWorker.isRunning():
            self.StreamWorker.SetHomography(self.H)


# ─────────────────────────────────────────────
# 主視窗
# ─────────────────────────────────────────────
class MainWindow(QMainWindow):

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle('ThermalFusion - 熱顯像融合工具')
        self.setMinimumSize(1300, 760)

        self.StreamTab = StreamTab()
        self.CalibTab  = CalibrationTab()
        self.CalibTab.HomographySaved.connect(self.StreamTab.UpdateHomography)

        tabs = QTabWidget()
        tabs.setFont(QFont(FONT, 11))
        tabs.addTab(self.StreamTab, '  即時串流  ')
        tabs.addTab(self.CalibTab,  '  相機標定  ')
        self.setCentralWidget(tabs)

        self.setStyleSheet('''
            QMainWindow, QWidget        { background: #1e1e1e; color: #ddd; }
            QGroupBox                   { border: 1px solid #555; border-radius: 4px;
                                          margin-top: 8px; padding-top: 8px; }
            QGroupBox::title            { subcontrol-origin: margin; left: 8px; color: #aaa; }
            QLineEdit                   { background: #2d2d2d; border: 1px solid #555;
                                          border-radius: 3px; color: #ddd; padding: 4px 8px; }
            QPushButton                 { background: #3a3a3a; border: 1px solid #555;
                                          border-radius: 3px; color: #ddd; padding: 5px 12px; }
            QPushButton:hover           { background: #4a4a4a; }
            QTabWidget::pane            { border: 1px solid #555; }
            QTabBar::tab                { background: #2a2a2a; color: #aaa;
                                          padding: 8px 20px; border: 1px solid #555;
                                          border-bottom: none; }
            QTabBar::tab:selected       { background: #1e1e1e; color: #fff; }
            QTableWidget                { background: #2a2a2a; border: 1px solid #444;
                                          gridline-color: #444; }
            QHeaderView::section        { background: #333; color: #ddd; padding: 4px;
                                          border: 1px solid #555; }
            QSlider::groove:horizontal  { background: #444; height: 6px; border-radius: 3px; }
            QSlider::handle:horizontal  { background: #2a5a8a; width: 14px; height: 14px;
                                          border-radius: 7px; margin: -4px 0; }
            QSplitter::handle           { background: #444; }
        ''')


def main() -> None:
    app = QApplication(sys.argv)
    app.setFont(QFont('Microsoft JhengHei', 10))
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
