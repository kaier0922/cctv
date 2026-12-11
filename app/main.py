#!/usr/bin/env python3
"""Single-camera CCTV avatar prototype; credentials are read from environment."""
from __future__ import annotations

import argparse
from functools import lru_cache
import logging
import os
import random
import signal
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

import cv2
import numpy as np
import yaml
import mediapipe as mp
try:
    from .mp_persondet import MPPersonDet
except ImportError:  # direct execution as `python app/main.py`
    from mp_persondet import MPPersonDet

ROOT = Path(__file__).resolve().parents[1]
LOG = logging.getLogger("cctv_avatar")


@dataclass
class Face:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0
    track_id: int = -1
    avatar: int = 0
    is_head_estimate: bool = False
    motion_dx: float = 0.0
    motion_dy: float = 0.0
    velocity_x: float = 0.0
    velocity_y: float = 0.0
    avatar_extent: float = 0.0
    expression: str = "neutral"
    expression_until: float = 0.0
    head_roll: float = 0.0


class YunetDetector:
    def __init__(self, model: Path, score: float, nms: float, top_k: int):
        if not model.is_file():
            raise FileNotFoundError(f"YuNet model missing: {model}")
        self.detector = cv2.FaceDetectorYN.create(
            str(model), "", (320, 320), score, nms, top_k
        )

    def detect(self, frame: np.ndarray) -> list[Face]:
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, rows = self.detector.detect(frame)
        if rows is None:
            return []
        return [Face(float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[14])) for r in rows]


class ExpressionDetector:
    """Low-rate facial expression coefficients; no identity embeddings are computed."""
    def __init__(self, model: Path, max_faces: int = 3):
        if not model.is_file():
            raise FileNotFoundError(f"Face Landmarker model missing: {model}")
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=max_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame: np.ndarray) -> list[tuple[Face, dict[str, float], float]]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.landmarker.detect(image)
        found = []
        for landmarks, categories in zip(result.face_landmarks, result.face_blendshapes):
            xs = [p.x for p in landmarks]; ys = [p.y for p in landmarks]
            x1, x2 = min(xs)*frame.shape[1], max(xs)*frame.shape[1]
            y1, y2 = min(ys)*frame.shape[0], max(ys)*frame.shape[0]
            if x2-x1 < 12 or y2-y1 < 12:
                continue
            values = {item.category_name: float(item.score) for item in categories}
            # Eye corner landmarks provide a stable roll estimate for the cartoon head.
            left, right = landmarks[33], landmarks[263]
            roll = float(np.degrees(np.arctan2(right.y-left.y, right.x-left.x)))
            found.append((Face(x1, y1, x2-x1, y2-y1), values, roll))
        return found

    def close(self) -> None:
        self.landmarker.close()


class Tracks:
    """Greedy IoU association with stable, non-identity-based avatar assignment."""
    def __init__(self, ttl: float = 6.0, max_targets: int = 0):
        self.ttl = ttl
        self.max_targets = max_targets
        self.items: dict[int, tuple[Face, float]] = {}
        self.next_id = 1

    @staticmethod
    def iou(a: Face, b: Face) -> float:
        x1, y1 = max(a.x, b.x), max(a.y, b.y)
        x2, y2 = min(a.x + a.w, b.x + b.w), min(a.y + a.h, b.y + b.h)
        inter = max(0, x2 - x1) * max(0, y2 - y1)
        return inter / max(1, a.w * a.h + b.w * b.h - inter)

    def update(self, faces: list[Face], now: float) -> list[Face]:
        for track_id in list(self.items):
            if now-self.items[track_id][1] > self.ttl:
                del self.items[track_id]
        if self.max_targets == 1:
            live = [(i, item[0], item[1]) for i, item in self.items.items()
                    if now-item[1] <= self.ttl]
            if live:
                _, old, seen = max(live, key=lambda item: item[2])
                dt = max(0.04, now-seen)
                old_cx, old_cy = old.x+old.w/2, old.y+old.h/2
                pred_x, pred_y = old_cx+old.velocity_x*dt, old_cy+old.velocity_y*dt
                compatible = []
                for face in faces:
                    cx, cy = face.x+face.w/2, face.y+face.h/2
                    distance = ((cx-pred_x)**2+(cy-pred_y)**2)**0.5
                    scale = max(face.w, face.h, old.w, old.h, 1.0)
                    radius = max(48.0, scale*2.5,
                                 dt*max(abs(old.velocity_x),abs(old.velocity_y))+scale)
                    ratio = min(face.w*face.h,old.w*old.h)/max(face.w*face.h,old.w*old.h,1.0)
                    if ratio >= 0.03 and distance <= radius:
                        compatible.append((distance/radius-face.score*0.02, face))
                faces = [min(compatible, key=lambda item:item[0])[1]] if compatible else []
            elif faces:
                faces = [max(faces, key=lambda face: face.score)]
        if self.max_targets > 1:
            # Process the strongest candidates first; lower-confidence extras are
            # ignored once the configured number of live tracks is occupied.
            faces = sorted(faces, key=lambda face: face.score, reverse=True)
        unused = set(self.items)
        accepted: list[Face] = []
        for face in faces:
            candidates: list[tuple[float, int]] = []
            for track_id in unused:
                old, old_seen = self.items[track_id]
                iou = self.iou(face, old)
                old_cx, old_cy = old.x + old.w/2, old.y + old.h/2
                cx, cy = face.x + face.w/2, face.y + face.h/2
                dt = max(0.04, now-old_seen)
                pred_cx, pred_cy = old_cx + old.velocity_x*dt, old_cy + old.velocity_y*dt
                distance = ((cx-pred_cx)**2 + (cy-pred_cy)**2) ** 0.5
                scale = max(face.w, face.h, old.w, old.h, 1.0)
                area_ratio = min(face.w*face.h, old.w*old.h) / max(face.w*face.h, old.w*old.h, 1.0)
                radius = max(48.0, scale*2.5, dt*max(abs(old.velocity_x), abs(old.velocity_y)) + scale)
                # Person-head and face boxes have different sizes; predicted position
                # and a broad scale ratio keep them linked through detector switching.
                if area_ratio >= 0.03 and distance <= radius:
                    candidates.append((iou + 0.5*(1.0-distance/radius), track_id))
            match = max(candidates, default=(0.0, -1))[1]
            if match >= 0:
                old, _ = self.items[match]
                face.track_id, face.avatar = match, old.avatar
                if now < old.expression_until:
                    face.expression = old.expression
                    face.expression_until = old.expression_until
                face.head_roll = old.head_roll
                dt = max(0.04, now-self.items[match][1])
                dx = (face.x + face.w/2) - (old.x + old.w/2)
                dy = (face.y + face.h/2) - (old.y + old.h/2)
                face.motion_dx, face.motion_dy = dx, dy
                face.velocity_x = 0.5*old.velocity_x + 0.5*dx/dt
                face.velocity_y = 0.5*old.velocity_y + 0.5*dy/dt
                current_extent = max(face.w, face.h)
                old_extent = old.avatar_extent or max(old.w, old.h)
                face.avatar_extent = 0.35*current_extent + 0.65*old_extent
                # Smooth detector jitter while allowing the sticker to follow movement.
                face.x = 0.65*face.x + 0.35*old.x
                face.y = 0.65*face.y + 0.35*old.y
                face.w = 0.65*face.w + 0.35*old.w
                face.h = 0.65*face.h + 0.35*old.h
                unused.discard(match)
            else:
                if self.max_targets > 0 and len(self.items) >= self.max_targets:
                    continue
                # Use small animal stickers for small/far detections and larger
                # character/helmet stickers for larger nearby detections.
                pool = (0, 1) if max(face.w, face.h) < 32 else (2, 3)
                face.track_id, face.avatar = self.next_id, random.choice(pool)
                face.avatar_extent = max(face.w, face.h)
                self.next_id += 1
            self.items[face.track_id] = (face, now)
            accepted.append(face)
        for track_id in list(self.items):
            if now - self.items[track_id][1] > self.ttl:
                del self.items[track_id]
        return accepted


@lru_cache(maxsize=4)
def avatar_image(kind: int) -> np.ndarray | None:
    """Load a generated transparent avatar sticker from the local asset library."""
    avatar_files = sorted((ROOT / "assets/avatars").glob("*.png"))
    if not avatar_files:
        return None
    image = cv2.imread(str(avatar_files[kind % len(avatar_files)]), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        LOG.warning("Avatar asset is missing an alpha channel")
        return None
    return image


@lru_cache(maxsize=4)
def expression_avatar_image(expression: str) -> np.ndarray | None:
    """Load a same-character expression frame generated from the H3 clip."""
    path = ROOT / "assets/avatars/pig-expressions" / f"{expression}.png"
    if not path.is_file():
        return None
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        LOG.warning("Expression avatar is missing an alpha channel: %s", path.name)
        return None
    return image


def draw_avatar(size: int, kind: int, expression: str = "neutral") -> np.ndarray:
    """Resize one transparent sticker, keeping the procedural fallback available."""
    s = max(16, size)
    source = expression_avatar_image(expression)
    if source is None:
        source = avatar_image(kind)
    if source is not None:
        return cv2.resize(source, (s, s), interpolation=cv2.INTER_AREA)
    s = max(48, size)
    im = np.zeros((s, s, 4), dtype=np.uint8)
    c = s // 2
    palettes = [(235, 210, 245), (95, 200, 90), (225, 170, 225), (175, 210, 235)]
    skin = palettes[kind % len(palettes)]
    # Ears / head silhouette.
    if kind == 0:
        cv2.ellipse(im, (int(c*.72), int(c*.46)), (int(s*.12), int(s*.28)), -18, 0, 360, (240, 240, 250, 255), -1, cv2.LINE_AA)
        cv2.ellipse(im, (int(c*1.28), int(c*.46)), (int(s*.12), int(s*.28)), 18, 0, 360, (240, 240, 250, 255), -1, cv2.LINE_AA)
        cv2.ellipse(im, (int(c*.72), int(c*.46)), (int(s*.045), int(s*.19)), -18, 0, 360, (150, 120, 190, 255), -1, cv2.LINE_AA)
        cv2.ellipse(im, (int(c*1.28), int(c*.46)), (int(s*.045), int(s*.19)), 18, 0, 360, (150, 120, 190, 255), -1, cv2.LINE_AA)
    elif kind == 1:
        cv2.circle(im, (int(s*.25), int(s*.35)), int(s*.12), (*skin, 255), -1, cv2.LINE_AA)
        cv2.circle(im, (int(s*.75), int(s*.35)), int(s*.12), (*skin, 255), -1, cv2.LINE_AA)
    elif kind == 2:
        cv2.ellipse(im, (int(s*.5), int(s*.72)), (int(s*.11), int(s*.16)), 0, 0, 360, (130, 140, 230, 255), -1, cv2.LINE_AA)
    else:
        cv2.ellipse(im, (int(s*.5), int(s*.68)), (int(s*.12), int(s*.20)), 0, 0, 360, (130, 160, 220, 255), -1, cv2.LINE_AA)
    cv2.ellipse(im, (c, int(s*.60)), (int(s*.36), int(s*.35)), 0, 0, 360, (*skin, 255), -1, cv2.LINE_AA)
    for ex in (int(s*.38), int(s*.62)):
        cv2.circle(im, (ex, int(s*.54)), max(2, s//28), (45, 40, 55, 255), -1, cv2.LINE_AA)
    cv2.ellipse(im, (c, int(s*.70)), (max(3, s//20), max(2, s//40)), 0, 0, 180, (70, 55, 80, 255), max(1, s//45), cv2.LINE_AA)
    return im


def overlay_avatar(frame: np.ndarray, face: Face) -> None:
    h, w = frame.shape[:2]
    # Center the sticker on the face/head rather than stretching it down the torso.
    scale = 1.40 if face.is_head_estimate else 1.75
    measured_extent = face.avatar_extent or max(face.w, face.h)
    side = max(28, int(measured_extent * scale))
    cx = face.x + face.w/2
    cy = face.y + face.h*(0.45 if face.is_head_estimate else 0.56)
    x, y = int(round(cx-side/2)), int(round(cy-side/2))
    x1, y1, x2, y2 = max(0, x), max(0, y), min(w, x+side), min(h, y+side)
    if x2 <= x1 or y2 <= y1:
        return
    patch = draw_avatar(side, face.avatar, face.expression)
    angle = float(np.clip(face.head_roll - face.motion_dx*1.5, -18, 18))
    if abs(angle) >= 0.5:
        matrix = cv2.getRotationMatrix2D((side/2, side/2), angle, 1.0)
        patch = cv2.warpAffine(
            patch, matrix, (side, side), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
    patch = patch[y1-y:y2-y, x1-x:x2-x]
    alpha = patch[:, :, 3:4].astype(np.float32) / 255.0
    dst = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = (patch[:, :, :3] * alpha + dst * (1-alpha)).astype(np.uint8)
    # Small, readable overlays make the pig react without changing its identity.
    cx_i, top_i = int(round(cx)), max(8, y-3)
    unit = max(8, side//10)
    if face.expression == "smile":
        for hx, hy, radius in ((cx_i-unit, top_i, unit),
                               (cx_i+unit, top_i+unit, max(6, unit*3//4))):
            color = (70, 90, 255)
            cv2.circle(frame, (hx-radius//2, hy), max(2, radius//2), color, -1, cv2.LINE_AA)
            cv2.circle(frame, (hx+radius//2, hy), max(2, radius//2), color, -1, cv2.LINE_AA)
            heart_tip = np.array([[hx-radius, hy], [hx+radius, hy],
                                  [hx, hy+radius*2]], dtype=np.int32)
            cv2.fillConvexPoly(frame, heart_tip, color, cv2.LINE_AA)
    elif face.expression == "surprised":
        # A tiny crown pops above the sticker while the mouth-open expression lasts.
        crown = np.array([[cx_i-unit, top_i+unit], [cx_i-unit, top_i-unit],
                          [cx_i-unit//3, top_i], [cx_i, top_i-unit*2],
                          [cx_i+unit//3, top_i], [cx_i+unit, top_i-unit],
                          [cx_i+unit, top_i+unit]], dtype=np.int32)
        cv2.fillConvexPoly(frame, crown, (30, 205, 255), cv2.LINE_AA)
        cv2.polylines(frame, [crown], True, (30, 130, 220), max(1, unit//4), cv2.LINE_AA)


def apply_expression_results(faces: list[Face], results: list[tuple[Face, dict[str, float], float]], now: float) -> list[str]:
    """Attach expression state to the nearest currently tracked face box."""
    matched_expressions: list[str] = []
    for measured, values, roll in results:
        candidates = []
        for face in faces:
            if face.is_head_estimate:
                continue
            dx = (face.x+face.w/2) - (measured.x+measured.w/2)
            dy = (face.y+face.h/2) - (measured.y+measured.h/2)
            radius = max(face.w, face.h, measured.w, measured.h, 1.0)
            distance = (dx*dx+dy*dy)**0.5/radius
            if distance < 1.0:
                candidates.append((distance, face))
        if not candidates:
            continue
        _, face = min(candidates, key=lambda item: item[0])
        smile_left = values.get("mouthSmileLeft", 0)
        smile_right = values.get("mouthSmileRight", 0)
        smile = (smile_left+smile_right)/2
        blink = max(values.get("eyeBlinkLeft", 0), values.get("eyeBlinkRight", 0))
        jaw = values.get("jawOpen", 0)
        expression = ("smile" if max(smile_left, smile_right) >= 0.35 and smile >= 0.25
                     else "surprised" if jaw >= 0.50
                     else "blink" if blink >= 0.62 else "neutral")
        matched_expressions.append(expression)
        previous_expression = face.expression
        if expression != "neutral":
            hold_seconds = {"smile": 1.5, "surprised": 1.2, "blink": 0.65}[expression]
            face.expression, face.expression_until = expression, now + hold_seconds
        if face.expression != previous_expression:
            LOG.info("expression_transition track=%d state=%s smile=%.2f jaw=%.2f blink=%.2f",
                     face.track_id, face.expression, smile, jaw, blink)
        face.head_roll = float(np.clip(roll, -18, 18))
    return matched_expressions


def fail_closed(frame: np.ndarray) -> np.ndarray:
    # Full-frame pixelation is the fallback whenever no usable head estimate exists.
    h, w = frame.shape[:2]
    small = cv2.resize(frame, (max(1, w//24), max(1, h//24)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def render_safe_frame(frame: np.ndarray, faces: list[Face], people: np.ndarray) -> tuple[np.ndarray, bool]:
    """Overlay each available estimate; leave the live scene visible otherwise."""
    if not faces:
        return frame.copy(), False
    result = frame.copy()
    for face in faces:
        overlay_avatar(result, face)
    return result, False


def estimate_heads_from_people(people: np.ndarray) -> list[Face]:
    """Estimate the head area near the top of each MediaPipe person box."""
    heads: list[Face] = []
    if people is None or len(people) == 0:
        return heads
    for row in people:
        x1, y1, x2, y2 = map(float, row[:4])
        score = float(row[12])
        box_w, box_h = x2-x1, y2-y1
        if (score < 0.35 or box_w < 12 or box_h < 16 or not np.isfinite(row[:13]).all()):
            return []
        head_h = max(12.0, min(box_h * 0.30, box_w * 0.75))
        head_w = max(head_h * 0.82, box_w * 0.32)
        center_x = (x1+x2)/2
        head_top = y1 + box_h * 0.08 - head_h * 0.20
        heads.append(Face(center_x-head_w/2, head_top,
                          head_w, head_h, score, is_head_estimate=True))
    return heads


def filter_person_detections(people: np.ndarray, width: int, height: int) -> np.ndarray:
    """Drop malformed/off-screen person boxes from the prototype model."""
    if people is None or len(people) == 0:
        return np.empty((0, 13), dtype=np.float32)
    valid = []
    for row in people:
        x1, y1, x2, y2 = map(float, row[:4])
        box_w, box_h = x2-x1, y2-y1
        cx, cy = (x1+x2)/2, (y1+y2)/2
        if (np.isfinite(row[:13]).all() and float(row[12]) >= 0.35
                and box_w >= 12 and box_h >= 16
                and -0.10*width <= cx <= 1.10*width
                and -0.10*height <= cy <= 1.10*height):
            valid.append(row)
    return np.asarray(valid, dtype=np.float32).reshape((-1, 13))


class Preview:
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None

    def update(self, frame: np.ndarray) -> None:
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            with self.lock:
                self.jpeg = data.tobytes()

    def handler(self):
        preview = self
        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    body = ('<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
                            '<meta name="viewport" content="width=device-width,initial-scale=1">'
                            '<title>CCTV AI Avatar Preview</title><style>'
                            'body{margin:0;background:#101318;color:#e8edf2;font:16px sans-serif}'
                            'main{max-width:1100px;margin:24px auto;padding:0 16px}'
                            '.card{background:#1b222b;border-radius:12px;padding:16px}'
                            'img{display:block;width:100%;height:auto;background:#000;border-radius:8px}'
                            '.muted{color:#aab6c4}</style><main><h1>CCTV AI 实时头像预览</h1>'
                            '<section class="card"><img src="stream" alt="处理后实时预览">'
                            '<p class="muted">实时预览：检测到的人脸/人体会叠加卡通头像；暂未检测到时显示原画面。'
                            '默认不保存录像和音频。</p></section></main></html>').encode("utf-8")
                    self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.end_headers(); self.wfile.write(body); return
                if self.path != "/stream":
                    self.send_error(404); return
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()
                try:
                    while True:
                        with preview.lock: img = preview.jpeg
                        if img:
                            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + img + b"\r\n")
                        time.sleep(0.08)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            def log_message(self, *_args):
                pass
        return H


class LatestFrameCapture:
    """Drain RTSP continuously and retain only the newest decoded frame."""
    def __init__(self, url: str):
        self.capture = cv2.VideoCapture(
            url, cv2.CAP_FFMPEG,
            [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
             cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000],
        )
        self.opened = self.capture.isOpened()
        self.stopping = threading.Event()
        self.lock = threading.Lock()
        self.latest: np.ndarray | None = None
        self.sequence = 0
        self.consumed_sequence = 0
        self.dropped_frames = 0
        if self.opened:
            # Some OpenCV backends honor this; the reader thread also drains
            # frames so a slower inference loop cannot accumulate old images.
            self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.reader = threading.Thread(target=self._drain, daemon=True)
            self.reader.start()
        else:
            self.reader = None

    def _drain(self) -> None:
        while not self.stopping.is_set():
            ok, frame = self.capture.read()
            if not ok or frame is None:
                break
            with self.lock:
                self.sequence += 1
                self.latest = frame

    def isOpened(self) -> bool:
        return self.opened and not self.stopping.is_set() and (
            self.reader is not None and self.reader.is_alive()
        )

    def get(self, prop: int) -> float:
        return float(self.capture.get(prop)) if self.opened else 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with self.lock:
                if self.sequence > self.consumed_sequence and self.latest is not None:
                    self.dropped_frames += max(0, self.sequence-self.consumed_sequence-1)
                    self.consumed_sequence = self.sequence
                    return True, self.latest.copy()
            if not self.isOpened():
                return False, None
            time.sleep(0.002)
        return False, None

    def release(self) -> None:
        self.stopping.set()
        if self.reader is not None:
            self.reader.join(timeout=5.5)
        self.capture.release()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_rtsp_url(cfg: dict[str, Any]) -> str:
    camera = cfg["camera"]
    user = os.getenv(camera.get("username_env", "CCTV_RTSP_USERNAME"), "")
    password = os.getenv(camera.get("password_env", "CCTV_RTSP_PASSWORD"), "")
    if not user or not password:
        raise RuntimeError("Set CCTV_RTSP_USERNAME and CCTV_RTSP_PASSWORD in the environment")
    return (f"rtsp://{quote(user, safe='')}:{quote(password, safe='')}@"
            f"{camera['host']}:{camera['port']}{camera['path']}")


def run(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if cfg["camera"].get("transport", "tcp").lower() == "tcp":
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
    model_path = ROOT / cfg["ai"]["model"]
    detector = YunetDetector(model_path, cfg["ai"]["score_threshold"], cfg["ai"]["nms_threshold"], cfg["ai"]["top_k"])
    person_detector = MPPersonDet(
        str(ROOT / cfg["ai"]["person_model"]),
        scoreThreshold=cfg["ai"]["person_score_threshold"],
    )
    expression_detector = ExpressionDetector(
        ROOT / cfg["ai"].get("expression_model", "models/face_landmarker.task"),
        max_faces=int(cfg["ai"].get("max_targets", 3)),
    )
    tracks = Tracks(max_targets=int(cfg["ai"].get("max_targets", 0)))
    preview = Preview()
    host = cfg["output"]["preview_host"]
    port = args.preview_port if args.preview_port is not None else int(cfg["output"]["preview_port"])
    server = ThreadingHTTPServer((host, port), preview.handler())
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = make_rtsp_url(cfg)
    delay = float(cfg["video"]["reconnect_initial_seconds"])
    frame_count = 0; overlay_frames = 0; passthrough_frames = 0; detected_person_frames = 0
    expression_samples = 0; expression_faces_seen = 0; expression_matches = 0
    expression_smile_peak = 0.0
    fail_closed_frames = 0; t0 = time.monotonic(); capture = None
    try:
        while args.frames <= 0 or frame_count < args.frames:
            if capture is None or not capture.isOpened():
                if capture is not None: capture.release()
                LOG.info("Connecting to camera (credentials omitted)")
                capture = LatestFrameCapture(url)
                if not capture.isOpened():
                    LOG.warning("Camera connection failed; retrying after %.1fs", delay)
                    time.sleep(delay); delay = min(delay * 2, cfg["video"]["reconnect_max_seconds"]); capture = None; continue
                LOG.info("Camera connected")
                LOG.info("Decoded stream: %dx%d reported_fps=%.1f",
                         int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                         int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                         capture.get(cv2.CAP_PROP_FPS))
                delay = float(cfg["video"]["reconnect_initial_seconds"])
            ok, frame = capture.read()
            if not ok or frame is None:
                LOG.warning("No frame received; reconnecting")
                preview.update(np.zeros((360, 640, 3), dtype=np.uint8))
                capture.release(); capture = None; time.sleep(delay); continue
            try:
                # Keep the original frame for display, but cap detector input size
                # so a 1080p main stream can stay responsive on the CPU.
                inference_width = int(cfg["ai"].get("inference_width", 0))
                source_h, source_w = frame.shape[:2]
                if inference_width > 0 and source_w > inference_width:
                    ratio = inference_width / source_w
                    infer_h = max(1, int(round(source_h*ratio)))
                    infer_frame = cv2.resize(frame, (inference_width, infer_h),
                                             interpolation=cv2.INTER_AREA)
                    sx, sy = source_w/inference_width, source_h/infer_h
                else:
                    infer_frame, sx, sy = frame, 1.0, 1.0
                detected_faces = detector.detect(infer_frame)
                people = filter_person_detections(
                    person_detector.infer(infer_frame), infer_frame.shape[1], infer_frame.shape[0])
                if sx != 1.0 or sy != 1.0:
                    for face in detected_faces:
                        face.x *= sx; face.w *= sx
                        face.y *= sy; face.h *= sy
                    people = people.copy()
                    people[:, :12] *= np.asarray([sx, sy]*6, dtype=np.float32)
                if len(people): detected_person_frames += 1
                expression_results = []
                # Sample expressions at 5 Hz so detailed landmarks don't take over
                # the 19 FPS low-latency preview pipeline.
                if (detected_faces and
                        frame_count % int(cfg["ai"].get("expression_interval_frames", 4)) == 0):
                    expression_results = expression_detector.detect(infer_frame)
                    expression_samples += 1
                    expression_faces_seen += len(expression_results)
                    if expression_results:
                        expression_smile_peak = max(
                            expression_smile_peak,
                            *(max(scores.get("mouthSmileLeft", 0), scores.get("mouthSmileRight", 0))
                              for _, scores, _ in expression_results),
                        )
                    if sx != 1.0 or sy != 1.0:
                        for measured, _, _ in expression_results:
                            measured.x *= sx; measured.w *= sx
                            measured.y *= sy; measured.h *= sy
                if detected_faces:
                    candidates = detected_faces
                else:
                    # Turned-away faces can fall outside YuNet's face-only capability.
                    candidates = estimate_heads_from_people(people)
                faces = tracks.update(candidates, time.monotonic())
                expression_matches += len(apply_expression_results(faces, expression_results, time.monotonic()))
                frame, was_fail_closed = render_safe_frame(frame, faces, people)
                if faces:
                    overlay_frames += 1
                elif not was_fail_closed:
                    passthrough_frames += 1
                else:
                    fail_closed_frames += 1
            except Exception as exc:
                LOG.error("Frame processing failed (%s); pixelated fallback active", type(exc).__name__)
                frame = fail_closed(frame)
                fail_closed_frames += 1
            preview.update(frame)
            if args.output:
                if args.writer is None:
                    h, w = frame.shape[:2]
                    args.writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), 20, (w, h))
                    if not args.writer.isOpened(): raise RuntimeError("Cannot open requested output file")
                args.writer.write(frame)
            frame_count += 1
            if frame_count % 100 == 0:
                elapsed = max(0.001, time.monotonic()-t0)
                LOG.info("frames=%d fps=%.1f dropped_input=%d overlay_frames=%d passthrough_frames=%d person_frames=%d fail_closed=%d expr_samples=%d expr_faces=%d expr_matches=%d expr_smile_peak=%.2f",
                         frame_count, frame_count/elapsed, capture.dropped_frames,
                         overlay_frames, passthrough_frames,
                         detected_person_frames, fail_closed_frames, expression_samples,
                         expression_faces_seen, expression_matches, expression_smile_peak)
        elapsed = max(0.001, time.monotonic()-t0)
        LOG.info("Stopped: frames=%d average_fps=%.1f frames_with_overlays=%d passthrough_frames=%d "
                 "frames_with_people=%d fail_closed_frames=%d",
                 frame_count, frame_count/elapsed, overlay_frames, passthrough_frames,
                 detected_person_frames, fail_closed_frames)
        return 0
    finally:
        if capture is not None: capture.release()
        expression_detector.close()
        if args.writer is not None: args.writer.release()
        server.shutdown(); server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/example.yaml")
    parser.add_argument("--frames", type=int, default=0, help="stop after N frames; 0 runs continuously")
    parser.add_argument("--output", help="optional processed MP4 output for controlled tests; disabled by default")
    parser.add_argument("--preview-port", type=int, help="override local preview port; use 0 for an ephemeral port")
    parser.set_defaults(writer=None)
    args = parser.parse_args()
    # OpenCV DNN otherwise fans out across every core on this host.
    cv2.setNumThreads(6)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
