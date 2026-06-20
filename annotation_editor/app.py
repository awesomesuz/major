import sys
import os
import json
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QLabel, QVBoxLayout, QHBoxLayout,
    QWidget, QFileDialog, QComboBox, QListWidget, QListWidgetItem, QGroupBox,
    QFormLayout, QDoubleSpinBox, QMessageBox, QSplitter, QProgressBar, QStatusBar
)
from PyQt5.QtGui import QPainter, QPen, QBrush, QColor, QFont, QImage, QTransform, QCursor
from PyQt5.QtCore import Qt, QPoint, QPointF, pyqtSignal

# ==============================================================================
# KEYPOINT SCHEMAS & UTILITIES
# ==============================================================================

# Flat sequence list of 51 keypoints:
# (Category, Key, Display Name, Is Finger, Finger Joint Index if Finger)
KEYPOINT_DEFS = [
    # Head (5 points)
    ("head", "forehead", "Head: Forehead", False),
    ("head", "nose", "Head: Nose", False),
    ("head", "chin", "Head: Chin", False),
    ("head", "right_ear", "Head: Right Ear", False),
    ("head", "left_ear", "Head: Left Ear", False),
    
    # Right Arm (3 points)
    ("right", "shoulder", "Right Arm: Shoulder", False),
    ("right", "elbow", "Right Arm: Elbow", False),
    ("right", "wrist", "Right Arm: Wrist", False),
    
    # Right Fingers (20 points: 5 fingers * 4 joints)
    ("right_fingers", "thumb", "Right Thumb 1", True, 0),
    ("right_fingers", "thumb", "Right Thumb 2", True, 1),
    ("right_fingers", "thumb", "Right Thumb 3", True, 2),
    ("right_fingers", "thumb", "Right Thumb 4", True, 3),
    
    ("right_fingers", "index", "Right Index 1", True, 0),
    ("right_fingers", "index", "Right Index 2", True, 1),
    ("right_fingers", "index", "Right Index 3", True, 2),
    ("right_fingers", "index", "Right Index 4", True, 3),
    
    ("right_fingers", "middle", "Right Middle 1", True, 0),
    ("right_fingers", "middle", "Right Middle 2", True, 1),
    ("right_fingers", "middle", "Right Middle 3", True, 2),
    ("right_fingers", "middle", "Right Middle 4", True, 3),
    
    ("right_fingers", "ring", "Right Ring 1", True, 0),
    ("right_fingers", "ring", "Right Ring 2", True, 1),
    ("right_fingers", "ring", "Right Ring 3", True, 2),
    ("right_fingers", "ring", "Right Ring 4", True, 3),
    
    ("right_fingers", "pinky", "Right Pinky 1", True, 0),
    ("right_fingers", "pinky", "Right Pinky 2", True, 1),
    ("right_fingers", "pinky", "Right Pinky 3", True, 2),
    ("right_fingers", "pinky", "Right Pinky 4", True, 3),
    
    # Left Arm (3 points)
    ("left", "shoulder", "Left Arm: Shoulder", False),
    ("left", "elbow", "Left Arm: Elbow", False),
    ("left", "wrist", "Left Arm: Wrist", False),
    
    # Left Fingers (20 points: 5 fingers * 4 joints)
    ("left_fingers", "thumb", "Left Thumb 1", True, 0),
    ("left_fingers", "thumb", "Left Thumb 2", True, 1),
    ("left_fingers", "thumb", "Left Thumb 3", True, 2),
    ("left_fingers", "thumb", "Left Thumb 4", True, 3),
    
    ("left_fingers", "index", "Left Index 1", True, 0),
    ("left_fingers", "index", "Left Index 2", True, 1),
    ("left_fingers", "index", "Left Index 3", True, 2),
    ("left_fingers", "index", "Left Index 4", True, 3),
    
    ("left_fingers", "middle", "Left Middle 1", True, 0),
    ("left_fingers", "middle", "Left Middle 2", True, 1),
    ("left_fingers", "middle", "Left Middle 3", True, 2),
    ("left_fingers", "middle", "Left Middle 4", True, 3),
    
    ("left_fingers", "ring", "Left Ring 1", True, 0),
    ("left_fingers", "ring", "Left Ring 2", True, 1),
    ("left_fingers", "ring", "Left Ring 3", True, 2),
    ("left_fingers", "ring", "Left Ring 4", True, 3),
    
    ("left_fingers", "pinky", "Left Pinky 1", True, 0),
    ("left_fingers", "pinky", "Left Pinky 2", True, 1),
    ("left_fingers", "pinky", "Left Pinky 3", True, 2),
    ("left_fingers", "pinky", "Left Pinky 4", True, 3),
]


def load_json_safe(path):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if not content:
                    return {}
                return json.loads(content)
        except Exception:
            return {}
    return {}


def save_json(path, data):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except Exception as e:
        print(f"Error saving JSON to {path}: {e}")


def annotation_to_flat_list(anno):
    """Convert nested annotation JSON dictionary into a flat 51-keypoint list."""
    flat = [None] * 51
    
    for idx, definition in enumerate(KEYPOINT_DEFS):
        category = definition[0]
        name = definition[1]
        
        if category == "head":
            pt = anno.get("head", {}).get(name)
            if pt:
                flat[idx] = pt
        elif category == "right":
            pt = anno.get("right", {}).get(name)
            if pt:
                flat[idx] = pt
        elif category == "left":
            pt = anno.get("left", {}).get(name)
            if pt:
                flat[idx] = pt
        elif category == "right_fingers":
            j_idx = definition[4]
            pts_list = anno.get("right", {}).get("fingers", {}).get(name, [])
            if j_idx < len(pts_list):
                flat[idx] = pts_list[j_idx]
        elif category == "left_fingers":
            j_idx = definition[4]
            pts_list = anno.get("left", {}).get("fingers", {}).get(name, [])
            if j_idx < len(pts_list):
                flat[idx] = pts_list[j_idx]
                
    return flat


def flat_list_to_annotation(flat, image_name, width, height, head_vis=1.0, right_vis=1.0, left_vis=1.0):
    """Convert flat 51-keypoint list back into the structured nested joints dictionary."""
    anno = {
        "image_name": image_name,
        "width": width,
        "height": height,
        "head_visibility": head_vis,
        "right_hand_visibility": right_vis,
        "left_hand_visibility": left_vis,
        "head": {},
        "right": {
            "shoulder": [0.0, 0.0, 0],
            "elbow": [0.0, 0.0, 0],
            "wrist": [0.0, 0.0, 0],
            "fingers": {
                "thumb": [[0.0, 0.0, 0]] * 4,
                "index": [[0.0, 0.0, 0]] * 4,
                "middle": [[0.0, 0.0, 0]] * 4,
                "ring": [[0.0, 0.0, 0]] * 4,
                "pinky": [[0.0, 0.0, 0]] * 4,
            }
        },
        "left": {
            "shoulder": [0.0, 0.0, 0],
            "elbow": [0.0, 0.0, 0],
            "wrist": [0.0, 0.0, 0],
            "fingers": {
                "thumb": [[0.0, 0.0, 0]] * 4,
                "index": [[0.0, 0.0, 0]] * 4,
                "middle": [[0.0, 0.0, 0]] * 4,
                "ring": [[0.0, 0.0, 0]] * 4,
                "pinky": [[0.0, 0.0, 0]] * 4,
            }
        }
    }
    
    for idx, definition in enumerate(KEYPOINT_DEFS):
        pt = flat[idx]
        if pt is None:
            pt = [0.0, 0.0, 0] # default to invisible/empty
            
        category = definition[0]
        name = definition[1]
        
        if category == "head":
            anno["head"][name] = pt
        elif category == "right":
            anno["right"][name] = pt
        elif category == "left":
            anno["left"][name] = pt
        elif category == "right_fingers":
            j_idx = definition[4]
            anno["right"]["fingers"][name][j_idx] = list(pt)
        elif category == "left_fingers":
            j_idx = definition[4]
            anno["left"]["fingers"][name][j_idx] = list(pt)
            
    return anno


# ==============================================================================
# CUSTOM ANNOTATION CANVAS
# ==============================================================================
class AnnotationCanvas(QWidget):
    # Signals to communicate coordinate changes
    points_changed = pyqtSignal()
    active_changed = pyqtSignal(int)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.image = None
        self.image_path = None
        
        # Flat list representing 51 keypoints: each element is [x_norm, y_norm, visibility] or None
        self.points = [None] * 51
        self.active_keypoint_index = 0
        
        # Zoom & Pan states
        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0, 0)
        self.is_panning = False
        self.last_mouse_pos = QPoint()
        
        # Dragging states
        self.dragged_point_index = -1
        self.hovered_point_index = -1
        
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

    def load_image(self, path, points=None):
        self.image_path = path
        self.image = QImage(path)
        
        if points:
            self.points = points
        else:
            self.points = [None] * 51
            
        self.active_keypoint_index = 0
        
        # Reset view transform on load
        self.reset_view()
        self.points_changed.emit()
        self.active_changed.emit(self.active_keypoint_index)

    def set_points(self, points):
        self.points = points
        self.update()
        self.points_changed.emit()

    def get_points(self):
        return self.points

    def set_active_index(self, index):
        if 0 <= index < 51:
            self.active_keypoint_index = index
            self.update()
            self.active_changed.emit(self.active_keypoint_index)

    def reset_view(self):
        self.zoom_factor = 1.0
        self.pan_offset = QPointF(0, 0)
        self.update()

    def undo_last_point(self):
        # Go back to previous placed point and clear it
        prev_idx = (self.active_keypoint_index - 1) % 51
        self.points[prev_idx] = None
        self.set_active_index(prev_idx)
        self.points_changed.emit()
        self.update()

    def skip_current_point(self):
        # Mark as invisible [0.0, 0.0, 0] and advance
        self.points[self.active_keypoint_index] = [0.0, 0.0, 0]
        next_idx = (self.active_keypoint_index + 1) % 51
        self.set_active_index(next_idx)
        self.points_changed.emit()
        self.update()

    def clear_current_point(self):
        self.points[self.active_keypoint_index] = None
        self.points_changed.emit()
        self.update()

    def clear_all_points(self):
        self.points = [None] * 51
        self.set_active_index(0)
        self.points_changed.emit()
        self.update()

    def get_transform(self):
        if not self.image or self.image.isNull():
            return QTransform()
            
        img_w = self.image.width()
        img_h = self.image.height()
        widget_w = self.width()
        widget_h = self.height()
        
        if img_w <= 0 or img_h <= 0 or widget_w <= 0 or widget_h <= 0:
            return QTransform()
            
        # Fit image conserving aspect ratio
        scale = min(widget_w / img_w, widget_h / img_h)
        ox = (widget_w - img_w * scale) / 2.0
        oy = (widget_h - img_h * scale) / 2.0
        
        # Transformation pipeline
        t = QTransform()
        
        # Panning
        t.translate(self.pan_offset.x(), self.pan_offset.y())
        
        # Zoom centered on widget middle
        cx = widget_w / 2.0
        cy = widget_h / 2.0
        t.translate(cx, cy)
        t.scale(self.zoom_factor, self.zoom_factor)
        t.translate(-cx, -cy)
        
        # Base translation & scale (centering the image)
        t.translate(ox, oy)
        t.scale(scale, scale)
        
        return t

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        
        # Slate background
        painter.fillRect(self.rect(), QColor("#0f172a"))
        
        # Canvas alignment grid
        painter.setPen(QPen(QColor("#1e293b"), 1, Qt.DashLine))
        grid_size = 40
        for x in range(0, self.width(), grid_size):
            painter.drawLine(x, 0, x, self.height())
        for y in range(0, self.height(), grid_size):
            painter.drawLine(0, y, self.width(), y)
            
        if not self.image or self.image.isNull():
            painter.setPen(QPen(QColor("#64748b"), 1))
            painter.setFont(QFont("Segoe UI", 13, QFont.Bold))
            painter.drawText(self.rect(), Qt.AlignCenter, "No Dataset Selected\n\nClick 'Load Dataset' to get started.")
            return
            
        # Draw Image
        t = self.get_transform()
        painter.setTransform(t)
        painter.drawImage(0, 0, self.image)
        
        # Draw Skeleton lines (restored coordinate mode to handle scaling cleanly)
        painter.resetTransform()
        self.draw_skeleton(painter, t)
        
        # Draw Points
        painter.setFont(QFont("Segoe UI", 8, QFont.Bold))
        for i, pt in enumerate(self.points):
            if pt is None or pt[2] == 0:
                continue
                
            # map normalized coordinates to pixel coords and then to widget coords
            img_pt = QPointF(pt[0] * self.image.width(), pt[1] * self.image.height())
            mapped_pt = t.map(img_pt)
            
            is_hovered = (i == self.hovered_point_index)
            is_dragged = (i == self.dragged_point_index)
            is_active = (i == self.active_keypoint_index)
            
            # Draw outer ring
            if is_dragged:
                painter.setBrush(QColor("#fbbf24")) # Amber 400
                outer_r = 9
            elif is_hovered:
                painter.setBrush(QColor("#facc15")) # Yellow 400
                outer_r = 8
            elif is_active:
                painter.setBrush(QColor("#6366f1")) # Indigo 500
                outer_r = 8
            else:
                painter.setBrush(QColor("#000000")) # Dark border
                outer_r = 7
                
            painter.setPen(Qt.NoPen)
            painter.drawEllipse(mapped_pt, outer_r, outer_r)
            
            # Inner circle
            if is_active:
                painter.setBrush(QColor("#a5b4fc")) # Light Indigo
            else:
                painter.setBrush(QColor("#ef4444")) # Bright Red
            painter.drawEllipse(mapped_pt, 4, 4)
            
            # Text overlay for joints index
            painter.setPen(QPen(QColor("#f8fafc"), 1))
            painter.drawText(mapped_pt + QPointF(8, -8), f"P{i+1}")
            
        # Draw target crosshair for active keypoint at mouse cursor if within image
        if self.underMouse() and self.dragged_point_index == -1:
            pass

        # Text overlay indicating selected joint
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(15, 23, 42, 220)) # Translucent Slate
        painter.drawRect(12, 12, 340, 56)
        
        painter.setPen(QPen(QColor("#f8fafc"), 1))
        painter.setFont(QFont("Segoe UI", 11, QFont.Bold))
        active_def = KEYPOINT_DEFS[self.active_keypoint_index]
        painter.drawText(22, 32, f"Active: {active_def[2]}")
        
        painter.setFont(QFont("Segoe UI", 8))
        painter.setPen(QPen(QColor("#94a3b8"), 1))
        painter.drawText(22, 50, f"Joint {self.active_keypoint_index+1}/51 • Scroll Wheel to Zoom • Middle Mouse Drag to Pan")

    def draw_skeleton(self, painter, t):
        # Connect name references to indices
        idx_map = {}
        for idx, d in enumerate(KEYPOINT_DEFS):
            if d[3]: # Finger
                key = f"{d[0]}_{d[1]}_{d[4]}"
            else:
                key = f"{d[0]}_{d[1]}"
            idx_map[key] = idx
            
        def get_pt(key):
            idx = idx_map.get(key)
            if idx is not None and idx < len(self.points):
                pt_val = self.points[idx]
                if pt_val and pt_val[2] == 1:
                    return QPointF(pt_val[0] * self.image.width(), pt_val[1] * self.image.height())
            return None
            
        # 1. Head (soft green connection lines)
        painter.setPen(QPen(QColor("#10b981"), 2))
        head_conns = [
            ("head_forehead", "head_nose"),
            ("head_nose", "head_chin"),
            ("head_forehead", "head_left_ear"),
            ("head_forehead", "head_right_ear"),
            ("head_left_ear", "head_chin"),
            ("head_right_ear", "head_chin")
        ]
        for a, b in head_conns:
            pa = get_pt(a)
            pb = get_pt(b)
            if pa and pb:
                painter.drawLine(t.map(pa), t.map(pb))
                
        # 2. Arms and Hands (Blue for right, Red for left)
        for side, side_prefix, color_hex in [("right", "right", "#3b82f6"), ("left", "left", "#f43f5e")]:
            painter.setPen(QPen(QColor(color_hex), 2))
            
            shoulder = get_pt(f"{side_prefix}_shoulder")
            elbow = get_pt(f"{side_prefix}_elbow")
            wrist = get_pt(f"{side_prefix}_wrist")
            
            if shoulder and elbow:
                painter.drawLine(t.map(shoulder), t.map(elbow))
            if elbow and wrist:
                painter.drawLine(t.map(elbow), t.map(wrist))
                
            # Fingers
            fingers = ["thumb", "index", "middle", "ring", "pinky"]
            knuckles = []
            for f in fingers:
                prev = wrist
                for j in range(4):
                    curr = get_pt(f"{side_prefix}_fingers_{f}_{j}")
                    if prev and curr:
                        painter.drawLine(t.map(prev), t.map(curr))
                    prev = curr
                
                # Collect knuckle point (joint index 0)
                if f != "thumb":
                    kn_pt = get_pt(f"{side_prefix}_fingers_{f}_0")
                    if kn_pt:
                        knuckles.append(kn_pt)
                        
            # Knuckle line
            for i in range(len(knuckles) - 1):
                painter.drawLine(t.map(knuckles[i]), t.map(knuckles[i+1]))

    def wheelEvent(self, event):
        if not self.image or self.image.isNull():
            return
            
        mouse_pos = event.pos()
        t = self.get_transform()
        inv_t, success = t.inverted()
        if not success:
            return
            
        img_pos_before = inv_t.map(QPointF(mouse_pos))
        
        angle = event.angleDelta().y()
        zoom_step = 1.15
        if angle > 0:
            self.zoom_factor *= zoom_step
        else:
            self.zoom_factor /= zoom_step
            
        self.zoom_factor = max(0.1, min(25.0, self.zoom_factor))
        
        # Adjust pan offset to maintain anchor alignment under mouse cursor
        cx = self.width() / 2.0
        cy = self.height() / 2.0
        center = QPointF(cx, cy)
        
        # Calculate fitting transform
        img_w = self.image.width()
        img_h = self.image.height()
        fit_scale = min(self.width() / img_w, self.height() / img_h)
        ox = (self.width() - img_w * fit_scale) / 2.0
        oy = (self.height() - img_h * fit_scale) / 2.0
        
        t_fit = QTransform().translate(ox, oy).scale(fit_scale, fit_scale)
        pt_fit = t_fit.map(img_pos_before)
        
        self.pan_offset = QPointF(mouse_pos) - center - self.zoom_factor * (pt_fit - center)
        self.update()

    def mousePressEvent(self, event):
        if not self.image or self.image.isNull():
            return
            
        # Panning start
        if event.button() == Qt.MiddleButton or (event.button() == Qt.LeftButton and event.modifiers() & Qt.ControlModifier):
            self.is_panning = True
            self.last_mouse_pos = event.pos()
            self.setCursor(Qt.ClosedHandCursor)
            return
            
        # Left Click: Place or Drag point
        if event.button() == Qt.LeftButton:
            t = self.get_transform()
            inv_t, success = t.inverted()
            if success:
                img_click_pt = inv_t.map(QPointF(event.pos()))
                
                # Check distance to find if clicking existing point
                pixel_scale = 1.0
                m1 = t.map(QPointF(0, 0))
                m2 = t.map(QPointF(1, 0))
                dist_1px = (m2 - m1).manhattanLength()
                if dist_1px > 0:
                    pixel_scale = dist_1px
                    
                threshold_img = 12.0 / pixel_scale # 12 pixels click radius
                
                clicked_idx = -1
                min_dist = float('inf')
                for idx, pt in enumerate(self.points):
                    if pt is not None and pt[2] == 1:
                        img_pt = QPointF(pt[0] * self.image.width(), pt[1] * self.image.height())
                        dist = (img_pt - img_click_pt).manhattanLength()
                        if dist < threshold_img and dist < min_dist:
                            min_dist = dist
                            clicked_idx = idx
                            
                if clicked_idx != -1:
                    # Modify existing point placement
                    self.dragged_point_index = clicked_idx
                    self.setCursor(Qt.SizeAllCursor)
                else:
                    # Place keypoint at current active index
                    px = max(0.0, min(float(self.image.width()), img_click_pt.x()))
                    py = max(0.0, min(float(self.image.height()), img_click_pt.y()))
                    
                    self.points[self.active_keypoint_index] = [
                        px / self.image.width(),
                        py / self.image.height(),
                        1 # Vis flag
                    ]
                    
                    self.points_changed.emit()
                    # Advance to next joint automatically
                    next_idx = (self.active_keypoint_index + 1) % 51
                    self.set_active_index(next_idx)
                    self.update()
                    
        # Right Click: Remove point or Undo
        elif event.button() == Qt.RightButton:
            t = self.get_transform()
            inv_t, success = t.inverted()
            if success:
                img_click_pt = inv_t.map(QPointF(event.pos()))
                
                pixel_scale = 1.0
                m1 = t.map(QPointF(0, 0))
                m2 = t.map(QPointF(1, 0))
                dist_1px = (m2 - m1).manhattanLength()
                if dist_1px > 0:
                    pixel_scale = dist_1px
                threshold_img = 12.0 / pixel_scale
                
                clicked_idx = -1
                min_dist = float('inf')
                for idx, pt in enumerate(self.points):
                    if pt is not None and pt[2] == 1:
                        img_pt = QPointF(pt[0] * self.image.width(), pt[1] * self.image.height())
                        dist = (img_pt - img_click_pt).manhattanLength()
                        if dist < threshold_img and dist < min_dist:
                            min_dist = dist
                            clicked_idx = idx
                            
                if clicked_idx != -1:
                    # Clear this specific point
                    self.points[clicked_idx] = None
                    self.points_changed.emit()
                    self.update()
                else:
                    # Undo last point
                    self.undo_last_point()

    def mouseMoveEvent(self, event):
        if not self.image or self.image.isNull():
            return
            
        if self.is_panning:
            delta = event.pos() - self.last_mouse_pos
            self.pan_offset += QPointF(delta)
            self.last_mouse_pos = event.pos()
            self.update()
            return
            
        if self.dragged_point_index != -1:
            t = self.get_transform()
            inv_t, success = t.inverted()
            if success:
                img_pt = inv_t.map(QPointF(event.pos()))
                px = max(0.0, min(float(self.image.width()), img_pt.x()))
                py = max(0.0, min(float(self.image.height()), img_pt.y()))
                
                self.points[self.dragged_point_index] = [
                    px / self.image.width(),
                    py / self.image.height(),
                    1 # Make sure visible
                ]
                self.points_changed.emit()
                self.update()
            return
            
        # Hover effect check
        t = self.get_transform()
        inv_t, success = t.inverted()
        if success:
            img_pt = inv_t.map(QPointF(event.pos()))
            
            pixel_scale = 1.0
            m1 = t.map(QPointF(0, 0))
            m2 = t.map(QPointF(1, 0))
            dist_1px = (m2 - m1).manhattanLength()
            if dist_1px > 0:
                pixel_scale = dist_1px
            threshold_img = 12.0 / pixel_scale
            
            hovered_idx = -1
            min_dist = float('inf')
            for idx, pt in enumerate(self.points):
                if pt is not None and pt[2] == 1:
                    img_key_pt = QPointF(pt[0] * self.image.width(), pt[1] * self.image.height())
                    dist = (img_key_pt - img_pt).manhattanLength()
                    if dist < threshold_img and dist < min_dist:
                        min_dist = dist
                        hovered_idx = idx
                        
            if hovered_idx != self.hovered_point_index:
                self.hovered_point_index = hovered_idx
                self.update()
                if hovered_idx != -1:
                    self.setCursor(Qt.PointingHandCursor)
                else:
                    self.setCursor(Qt.CrossCursor)

    def mouseReleaseEvent(self, event):
        if self.is_panning:
            self.is_panning = False
            self.setCursor(Qt.CrossCursor)
        if self.dragged_point_index != -1:
            self.dragged_point_index = -1
            self.setCursor(Qt.CrossCursor)


# ==============================================================================
# MAIN APPLICATION WINDOW
# ==============================================================================
class AnnotationApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Annotation Editor")
        self.resize(1280, 850)
        
        # State variables
        self.dataset_root = None
        self.collections = [] # list of collections
        self.images = [] # files in current collection
        
        self.current_collection = None
        self.current_image = None
        
        self.setup_ui()
        self.setup_shortcuts()
        self.apply_theme()
        
    def setup_ui(self):
        # 3-Panel Splitter
        main_splitter = QSplitter(Qt.Horizontal)
        self.setCentralWidget(main_splitter)
        
        # ---------------------------------------------------------
        # PANEL 1: Dataset & Navigation
        # ---------------------------------------------------------
        panel1 = QWidget()
        layout1 = QVBoxLayout(panel1)
        layout1.setContentsMargins(8, 8, 8, 8)
        
        # Load Group Box
        load_box = QGroupBox("Load Dataset")
        load_layout = QVBoxLayout(load_box)
        self.load_btn = QPushButton("Load Dataset")
        self.load_btn.clicked.connect(self.select_dataset)
        load_layout.addWidget(self.load_btn)
        
        self.dataset_lbl = QLabel("No dataset loaded.")
        self.dataset_lbl.setWordWrap(True)
        self.dataset_lbl.setStyleSheet("color: #64748b; font-size: 11px;")
        load_layout.addWidget(self.dataset_lbl)
        
        # Dropdowns Group Box
        nav_box = QGroupBox("Folder Hierarchy")
        nav_form = QFormLayout(nav_box)
        
        self.collection_combo = QComboBox()
        self.collection_combo.currentIndexChanged.connect(self.on_collection_changed)
        nav_form.addRow("Collection:", self.collection_combo)
        
        # Image list box
        images_box = QGroupBox("Image Navigation")
        images_layout = QVBoxLayout(images_box)
        
        self.image_list_widget = QListWidget()
        self.image_list_widget.currentRowChanged.connect(self.on_image_selected)
        images_layout.addWidget(self.image_list_widget)
        
        # Progress Tracking
        self.progress_bar = QProgressBar()
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setAlignment(Qt.AlignCenter)
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 1px solid #374151;
                border-radius: 4px;
                text-align: center;
                background-color: #111827;
                color: #f3f4f6;
            }
            QProgressBar::chunk {
                background-color: #10b981;
            }
        """)
        self.progress_lbl = QLabel("Progress: 0 / 0 images annotated")
        self.progress_lbl.setAlignment(Qt.AlignCenter)
        self.progress_lbl.setStyleSheet("font-size: 11px; color: #9ca3af;")
        images_layout.addWidget(self.progress_lbl)
        images_layout.addWidget(self.progress_bar)
        
        layout1.addWidget(load_box)
        layout1.addWidget(nav_box)
        layout1.addWidget(images_box)
        
        # ---------------------------------------------------------
        # PANEL 2: Keypoints Selection & Joint Properties
        # ---------------------------------------------------------
        panel2 = QWidget()
        layout2 = QVBoxLayout(panel2)
        layout2.setContentsMargins(8, 8, 8, 8)
        
        keypoints_box = QGroupBox("Joint Hierarchy (51 Keys)")
        keypoints_layout = QVBoxLayout(keypoints_box)
        
        self.keypoints_list_widget = QListWidget()
        self.keypoints_list_widget.currentRowChanged.connect(self.on_keypoint_list_selected)
        keypoints_layout.addWidget(self.keypoints_list_widget)
        
        # skip / clear actions
        actions_lay = QHBoxLayout()
        self.skip_btn = QPushButton("Skip (Space)")
        self.skip_btn.clicked.connect(self.skip_joint)
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear_joint)
        actions_lay.addWidget(self.skip_btn)
        actions_lay.addWidget(self.clear_btn)
        keypoints_layout.addLayout(actions_lay)
        
        self.clear_all_btn = QPushButton("Reset All 51 Keypoints")
        self.clear_all_btn.clicked.connect(self.clear_all_joints)
        self.clear_all_btn.setStyleSheet("background-color: #7f1d1d; border-color: #b91c1c; color: #fee2e2;")
        keypoints_layout.addWidget(self.clear_all_btn)
        
        # Hand / Head Visibilities Form
        vis_box = QGroupBox("Group Visibility Scores")
        vis_form = QFormLayout(vis_box)
        
        self.head_vis_spin = QDoubleSpinBox()
        self.head_vis_spin.setRange(0.0, 1.0)
        self.head_vis_spin.setSingleStep(0.05)
        self.head_vis_spin.setValue(1.0)
        vis_form.addRow("Head visibility:", self.head_vis_spin)
        
        self.right_hand_vis_spin = QDoubleSpinBox()
        self.right_hand_vis_spin.setRange(0.0, 1.0)
        self.right_hand_vis_spin.setSingleStep(0.05)
        self.right_hand_vis_spin.setValue(1.0)
        vis_form.addRow("Right hand vis:", self.right_hand_vis_spin)
        
        self.left_hand_vis_spin = QDoubleSpinBox()
        self.left_hand_vis_spin.setRange(0.0, 1.0)
        self.left_hand_vis_spin.setSingleStep(0.05)
        self.left_hand_vis_spin.setValue(1.0)
        vis_form.addRow("Left hand vis:", self.left_hand_vis_spin)
        
        layout2.addWidget(keypoints_box)
        layout2.addWidget(vis_box)
        
        # ---------------------------------------------------------
        # PANEL 3: Canvas Workspace
        # ---------------------------------------------------------
        panel3 = QWidget()
        layout3 = QVBoxLayout(panel3)
        layout3.setContentsMargins(8, 8, 8, 8)
        
        self.canvas = AnnotationCanvas()
        self.canvas.points_changed.connect(self.on_canvas_points_changed)
        self.canvas.active_changed.connect(self.on_canvas_active_changed)
        layout3.addWidget(self.canvas, 1)
        
        # Canvas Action Toolbar
        canvas_tools = QHBoxLayout()
        
        self.reset_view_btn = QPushButton("Reset View")
        self.reset_view_btn.clicked.connect(self.canvas.reset_view)
        
        self.prev_img_btn = QPushButton("◀ Prev Image")
        self.prev_img_btn.clicked.connect(self.prev_image)
        
        self.next_img_btn = QPushButton("Next Image ▶")
        self.next_img_btn.clicked.connect(self.next_image)
        
        self.save_btn = QPushButton("✔ Save and Next")
        self.save_btn.setObjectName("save_btn")
        self.save_btn.clicked.connect(self.save_and_next)
        
        canvas_tools.addWidget(self.reset_view_btn)
        canvas_tools.addSpacing(40)
        canvas_tools.addWidget(self.prev_img_btn)
        canvas_tools.addWidget(self.next_img_btn)
        canvas_tools.addWidget(self.save_btn)
        
        layout3.addLayout(canvas_tools)
        
        # Add to main splitter
        main_splitter.addWidget(panel1)
        main_splitter.addWidget(panel2)
        main_splitter.addWidget(panel3)
        
        main_splitter.setSizes([260, 240, 780])
        
        # Status Bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Select a dataset root directory to begin.")
        
        # Initialize keypoint list view items
        self.init_keypoint_list_items()
        
    def init_keypoint_list_items(self):
        self.keypoints_list_widget.clear()
        for i, definition in enumerate(KEYPOINT_DEFS):
            item = QListWidgetItem(f"○ P{i+1}: {definition[2]}")
            item.setForeground(QColor("#9ca3af"))
            self.keypoints_list_widget.addItem(item)
            
    def setup_shortcuts(self):
        # Shortcuts are handled directly in keyPressEvent override
        pass
        
    def keyPressEvent(self, event):
        # Route keys to action triggers
        if event.key() == Qt.Key_S:
            self.save_and_next()
        elif event.key() == Qt.Key_N:
            self.next_image()
        elif event.key() == Qt.Key_P:
            self.prev_image()
        elif event.key() == Qt.Key_Z:
            self.canvas.undo_last_point()
        elif event.key() == Qt.Key_Space or event.key() == Qt.Key_X:
            self.canvas.skip_current_point()
        else:
            super().keyPressEvent(event)
            
    def select_dataset(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Dataset Root Folder")
        if not dir_path:
            return
            
        if os.path.basename(os.path.normpath(dir_path)) == "early":
            self.dataset_root = os.path.dirname(os.path.normpath(dir_path))
            early_path = dir_path
        else:
            self.dataset_root = dir_path
            early_path = os.path.join(dir_path, "early")
            
        if not os.path.exists(early_path):
            QMessageBox.critical(
                self, "Directory Error", 
                "Missing 'early/' directory. Please select the dataset root folder or the 'early' folder directly."
            )
            return
            
        self.dataset_lbl.setText(f"Root: {self.dataset_root}")
        self.scan_dataset()
        
    def scan_dataset(self):
        early_path = os.path.join(self.dataset_root, "early")
        
        self.collections = []
        
        # List all subfolders in early/ as collections
        try:
            for coll in sorted(os.listdir(early_path)):
                c_path = os.path.join(early_path, coll)
                if os.path.isdir(c_path) and not coll.startswith('.'):
                    # Verify if collection has images
                    images = [f for f in os.listdir(c_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                    if images:
                        self.collections.append(coll)
        except Exception as e:
            QMessageBox.critical(self, "Scanning Error", f"Failed to scan directory: {e}")
            return
            
        # Update UI components
        self.collection_combo.blockSignals(True)
        self.collection_combo.clear()
        self.collection_combo.addItems(self.collections)
        self.collection_combo.blockSignals(False)
        
        if self.collections:
            self.collection_combo.setCurrentIndex(0)
            self.on_collection_changed(0)
            self.status_bar.showMessage("Dataset loaded successfully.")
        else:
            self.status_bar.showMessage("Scan completed: No valid collections found.")
            
    def on_collection_changed(self, index):
        if not self.collections or index < 0:
            return
        self.current_collection = self.collections[index]
        
        # Load images for selected collection
        coll_path = os.path.join(self.dataset_root, "early", self.current_collection)
        self.images = sorted([f for f in os.listdir(coll_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        self.image_list_widget.blockSignals(True)
        self.image_list_widget.clear()
        for img in self.images:
            self.image_list_widget.addItem(QListWidgetItem(img))
        self.image_list_widget.blockSignals(False)
        
        # Update progress indicators based on already annotated items
        self.update_image_list_indicators()
        
        if self.images:
            self.image_list_widget.setCurrentRow(0)
            
    def update_image_list_indicators(self):
        if not self.dataset_root or not self.current_collection:
            return
            
        ann_path = os.path.join(self.dataset_root, "final", self.current_collection, "annotation.json")
        ann_data = load_json_safe(ann_path)
        
        annotated_count = 0
        self.image_list_widget.blockSignals(True)
        for i in range(self.image_list_widget.count()):
            item = self.image_list_widget.item(i)
            img_name = self.images[i]
            
            # Check if this image has keypoints annotated
            # Try direct image key first, fallback to nested collection key
            img_ann = ann_data.get(img_name)
            if img_ann is None:
                img_ann = ann_data.get(self.current_collection, {}).get(img_name, {})
                
            has_points = False
            
            # Look inside points
            if isinstance(img_ann, dict) and "points" in img_ann:
                has_points = len(img_ann["points"]) > 0
            elif isinstance(img_ann, dict) and ("head" in img_ann or "right" in img_ann or "left" in img_ann):
                # Detailed format: check if there are any non-zero coordinate points
                has_points = True
                
            if has_points:
                item.setText(f"✓ {img_name}")
                item.setForeground(QColor("#4ade80")) # Slate-green
                annotated_count += 1
            else:
                item.setText(f"○ {img_name}")
                item.setForeground(QColor("#f3f4f6"))
                
        self.image_list_widget.blockSignals(False)
        
        # Update progress tracking widget
        total = len(self.images)
        self.progress_lbl.setText(f"Progress: {annotated_count} / {total} images done")
        if total > 0:
            val = int((annotated_count / total) * 100)
            self.progress_bar.setValue(val)
        else:
            self.progress_bar.setValue(0)

    def on_image_selected(self, index):
        if not self.images or index < 0:
            return
        self.current_image = self.images[index]
        
        img_path = os.path.join(self.dataset_root, "early", self.current_collection, self.current_image)
        
        # Load annotation
        flat_points = self.load_current_image_annotation()
        
        self.canvas.load_image(img_path, flat_points)
        self.status_bar.showMessage(f"Loaded: {self.current_collection}/{self.current_image}")
        
    def load_current_image_annotation(self):
        # 1. Search final/collection/annotation.json
        final_ann_path = os.path.join(self.dataset_root, "final", self.current_collection, "annotation.json")
        if os.path.exists(final_ann_path):
            ann_data = load_json_safe(final_ann_path)
            if self.current_image in ann_data:
                return self.parse_annotation_data(ann_data[self.current_image])
            elif self.current_collection in ann_data and self.current_image in ann_data[self.current_collection]:
                return self.parse_annotation_data(ann_data[self.current_collection][self.current_image])
                
        # 2. Check early/collection/annotation.json
        early_ann_path_coll = os.path.join(self.dataset_root, "early", self.current_collection, "annotation.json")
        if os.path.exists(early_ann_path_coll):
            ann_data = load_json_safe(early_ann_path_coll)
            if self.current_image in ann_data:
                return self.parse_annotation_data(ann_data[self.current_image])
            elif self.current_collection in ann_data and self.current_image in ann_data[self.current_collection]:
                return self.parse_annotation_data(ann_data[self.current_collection][self.current_image])
                
        # Return default empty list
        self.head_vis_spin.setValue(1.0)
        self.right_hand_vis_spin.setValue(1.0)
        self.left_hand_vis_spin.setValue(1.0)
        return [None] * 51

    def parse_annotation_data(self, img_data):
        if not isinstance(img_data, dict):
            return [None] * 51
            
        # Extract metadata visibilities
        self.head_vis_spin.setValue(img_data.get("head_visibility", 1.0))
        self.right_hand_vis_spin.setValue(img_data.get("right_hand_visibility", 1.0))
        self.left_hand_vis_spin.setValue(img_data.get("left_hand_visibility", 1.0))
        
        # Check if points is defined in simple format
        if "points" in img_data:
            # Simple format conversion (older files)
            simple_pts = img_data["points"]
            flat = [None] * 51
            
            # Map simple points indices direct if possible, else copy what's available
            for idx, pt in enumerate(simple_pts):
                if idx < 51:
                    flat[idx] = [pt["x"], pt["y"], 1]
            return flat
        else:
            # Map nested dictionary format
            return annotation_to_flat_list(img_data)

    def save_current_annotation(self):
        if not self.dataset_root or not self.current_collection or not self.current_image:
            return False
            
        # Get canvas coordinates
        flat_points = self.canvas.get_points()
        
        # Image dimensions
        width = self.canvas.image.width() if self.canvas.image else 0
        height = self.canvas.image.height() if self.canvas.image else 0
        
        # Get visibilities
        head_vis = self.head_vis_spin.value()
        right_vis = self.right_hand_vis_spin.value()
        left_vis = self.left_hand_vis_spin.value()
        
        # Convert flat list back to nested format
        nested_ann = flat_list_to_annotation(
            flat_points, self.current_image, width, height, 
            head_vis, right_vis, left_vis
        )
        
        # Destination file: final/collection/annotation.json
        ann_dir_final = os.path.join(self.dataset_root, "final", self.current_collection)
        os.makedirs(ann_dir_final, exist_ok=True)
        ann_path_final = os.path.join(ann_dir_final, "annotation.json")
        
        # Load existing json or initialize empty for final
        ann_data_final = load_json_safe(ann_path_final)
        ann_data_final[self.current_image] = nested_ann
        save_json(ann_path_final, ann_data_final)
        
        # Also save to early/collection/annotation.json
        ann_dir_early = os.path.join(self.dataset_root, "early", self.current_collection)
        os.makedirs(ann_dir_early, exist_ok=True)
        ann_path_early = os.path.join(ann_dir_early, "annotation.json")
        
        ann_data_early = load_json_safe(ann_path_early)
        ann_data_early[self.current_image] = nested_ann
        save_json(ann_path_early, ann_data_early)
        
        # Copy the image to the final folder as well
        import shutil
        img_src_path = os.path.join(self.dataset_root, "early", self.current_collection, self.current_image)
        img_dst_path = os.path.join(ann_dir_final, self.current_image)
        if os.path.exists(img_src_path):
            try:
                shutil.copy2(img_src_path, img_dst_path)
            except Exception as e:
                print(f"Error copying image to final folder: {e}")
                
        self.status_bar.showMessage(f"Saved: {self.current_collection}/{self.current_image}")
        return True

    def save_and_next(self):
        if self.save_current_annotation():
            self.update_image_list_indicators()
            
            # Go to next image in collection
            current_index = self.image_list_widget.currentRow()
            if current_index < len(self.images) - 1:
                self.image_list_widget.setCurrentRow(current_index + 1)
            else:
                QMessageBox.information(
                    self, "Collection Completed", 
                    "You have successfully annotated all images in this collection!"
                )

    def next_image(self):
        if not self.images:
            return
        current_index = self.image_list_widget.currentRow()
        if current_index < len(self.images) - 1:
            self.image_list_widget.setCurrentRow(current_index + 1)
        else:
            self.status_bar.showMessage("Already at the last image in the collection.")

    def prev_image(self):
        if not self.images:
            return
        current_index = self.image_list_widget.currentRow()
        if current_index > 0:
            self.image_list_widget.setCurrentRow(current_index - 1)
        else:
            self.status_bar.showMessage("Already at the first image in the collection.")

    def skip_joint(self):
        self.canvas.skip_current_point()
        
    def clear_joint(self):
        self.canvas.clear_current_point()
        
    def clear_all_joints(self):
        reply = QMessageBox.question(
            self, "Reset Confirmation", 
            "Are you sure you want to clear all 51 annotations for the current image?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.canvas.clear_all_points()

    # Callback syncing canvas point edits to UI list widget
    def on_canvas_points_changed(self):
        flat_points = self.canvas.get_points()
        for i, pt in enumerate(flat_points):
            item = self.keypoints_list_widget.item(i)
            if not item:
                continue
            name = KEYPOINT_DEFS[i][2]
            
            if pt is not None and pt[2] == 1:
                item.setText(f"✓ P{i+1}: {name}")
                item.setForeground(QColor("#4ade80")) # bright green
            elif pt is not None and pt[2] == 0:
                item.setText(f"× P{i+1}: {name} (Skipped)")
                item.setForeground(QColor("#f87171")) # muted red
            else:
                item.setText(f"○ P{i+1}: {name}")
                item.setForeground(QColor("#9ca3af")) # muted gray

    # Callback syncing canvas active joint selection to UI list selection
    def on_canvas_active_changed(self, active_index):
        self.keypoints_list_widget.blockSignals(True)
        self.keypoints_list_widget.setCurrentRow(active_index)
        self.keypoints_list_widget.blockSignals(False)

    def on_keypoint_list_selected(self, index):
        if index >= 0:
            self.canvas.set_active_index(index)

    def apply_theme(self):
        # Professional modern QSS Style Sheet
        qss = """
        QMainWindow {
            background-color: #0f172a; /* Slate 900 */
        }
        QWidget {
            font-family: 'Segoe UI', 'Outfit', sans-serif;
            color: #e2e8f0; /* Slate 200 */
            font-size: 13px;
        }
        QGroupBox {
            border: 1px solid #334155; /* Slate 700 */
            border-radius: 8px;
            margin-top: 14px;
            padding: 10px;
            background-color: #1e293b; /* Slate 800 */
            font-weight: bold;
        }
        QGroupBox::title {
            subcontrol-origin: margin;
            subcontrol-position: top left;
            left: 10px;
            padding: 0 5px;
            color: #818cf8; /* Indigo 400 */
        }
        QLabel {
            color: #cbd5e1; /* Slate 300 */
        }
        QPushButton {
            background-color: #312e81; /* Indigo 900 */
            border: 1px solid #4f46e5; /* Indigo 600 */
            border-radius: 6px;
            padding: 7px 14px;
            color: #e0e7ff; /* Indigo 100 */
            font-weight: 600;
        }
        QPushButton:hover {
            background-color: #4338ca; /* Indigo 700 */
            border-color: #6366f1; /* Indigo 500 */
        }
        QPushButton:pressed {
            background-color: #3730a3;
        }
        QPushButton#save_btn {
            background-color: #064e3b; /* Emerald 900 */
            border: 1px solid #059669; /* Emerald 600 */
            color: #d1fae5;
        }
        QPushButton#save_btn:hover {
            background-color: #047857; /* Emerald 700 */
            border-color: #10b981; /* Emerald 500 */
        }
        QPushButton#save_btn:pressed {
            background-color: #065f46;
        }
        QComboBox {
            background-color: #0f172a;
            border: 1px solid #334155;
            border-radius: 6px;
            padding: 5px 10px;
            color: #f8fafc;
            min-height: 24px;
        }
        QComboBox:hover {
            border-color: #6366f1;
        }
        QComboBox QAbstractItemView {
            background-color: #1e293b;
            border: 1px solid #334155;
            selection-background-color: #4f46e5;
            selection-color: #ffffff;
            outline: 0;
        }
        QListWidget {
            background-color: #0f172a;
            border: 1px solid #334155;
            border-radius: 6px;
            padding: 3px;
        }
        QListWidget::item {
            padding: 6px 10px;
            border-radius: 4px;
            margin-bottom: 2px;
        }
        QListWidget::item:hover {
            background-color: #1e293b;
            color: #ffffff;
        }
        QListWidget::item:selected {
            background-color: #4f46e5;
            color: #ffffff;
        }
        QDoubleSpinBox {
            background-color: #0f172a;
            border: 1px solid #334155;
            border-radius: 6px;
            padding: 4px 8px;
            color: #f8fafc;
        }
        QDoubleSpinBox:hover {
            border-color: #6366f1;
        }
        QScrollBar:vertical {
            border: none;
            background-color: #0f172a;
            width: 8px;
            margin: 0px;
        }
        QScrollBar::handle:vertical {
            background-color: #475569;
            min-height: 20px;
            border-radius: 4px;
        }
        QScrollBar::handle:vertical:hover {
            background-color: #64748b;
        }
        QStatusBar {
            background-color: #0f172a;
            border-top: 1px solid #1e293b;
            color: #94a3b8;
        }
        QStatusBar QLabel {
            color: #94a3b8;
        }
        QSplitter::handle {
            background-color: #1e293b;
        }
        """
        self.setStyleSheet(qss)


# ==============================================================================
# MAIN ENTRYPOINT
# ==============================================================================
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AnnotationApp()
    window.show()
    sys.exit(app.exec_())