"""Head-motion features on the 25 Hz model grid, as in training.

Per frame, MediaPipe Face Landmarker gives the head rotation and 478 landmarks; five region-averaged landmarks
(eyes, nose, ears) and the rotation make the "head5" block (deviation from a causal 10 s running mean, velocity,
acceleration and the head-centre position from a fit of the canonical face). Dense optical flow (OpenCV DIS) on
a fixed crop around the face (3 x 3 cells + median) and on a box that follows the head (4 x 4 cells + median)
adds the motion that landmark tracking misses. Everything is causal, so the same code serves the online and the
offline detector.
"""
from __future__ import annotations

import struct
import zipfile

import cv2
import numpy as np
from scipy.signal import lfilter

FPS = 25.0  # model frame rate; one Mimi latent (12.5 Hz) = 2 model frames
HOP = 1.0 / FPS
EMA_TAU = 10.0  # seconds, causal running mean
HISTORY = 2500  # frames that still affect the running means (10 x their time constant)

# 5 region-averaged landmarks: left eye, right eye, nose, left ear, right ear
HEAD5_REGIONS = [
    [130, 247, 30, 29, 27, 28, 56, 190, 243, 112, 26, 22, 23, 24, 110, 25],
    [463, 414, 286, 258, 257, 259, 260, 467, 359, 255, 339, 254, 253, 252, 256, 341],
    [51, 5, 281, 45, 4, 275, 220, 134, 236, 3, 195, 248, 456, 363, 440],
    [234, 93, 227, 137],
    [454, 323, 447, 366],
]
FLOW_DIM, FLOWHR_DIM = 20, 34


def euler_deg(R):
    """(n, 3, 3) rotation matrices -> (n, 3) [pitch, yaw, roll] in degrees."""
    pitch = np.arctan2(-R[:, 1, 2], R[:, 2, 2])
    yaw = np.arcsin(np.clip(R[:, 0, 2], -1, 1))
    roll = np.arctan2(-R[:, 0, 1], R[:, 0, 0])
    return np.degrees(np.stack([pitch, yaw, roll], 1))


def causal_ema(x, tau=EMA_TAU):
    a = HOP / tau
    zi = (1 - a) * x[:1]
    return lfilter([a], [1, a - 1], x, axis=0, zi=zi)[0]


def _causal_mean3(x):
    return (x + np.concatenate([x[:1], x[:-1]]) + np.concatenate([x[:1], x[:1], x[:-2]])[:len(x)]) / 3


def _rot_from_euler(pose):
    p, y, r = np.radians(pose).T
    cp, sp, cy, sy, cr, sr = np.cos(p), np.sin(p), np.cos(y), np.sin(y), np.cos(r), np.sin(r)
    one, zero = np.ones_like(p), np.zeros_like(p)
    Rx = np.stack([one, zero, zero, zero, cp, -sp, zero, sp, cp], 1).reshape(-1, 3, 3)
    Ry = np.stack([cy, zero, sy, zero, one, zero, -sy, zero, cy], 1).reshape(-1, 3, 3)
    Rz = np.stack([cr, -sr, zero, sr, cr, zero, zero, zero, one], 1).reshape(-1, 3, 3)
    return Rx @ Ry @ Rz


def _varint(b, i):
    r = s = 0
    while True:
        x = b[i]
        i += 1
        r |= (x & 0x7F) << s
        s += 7
        if x < 128:
            return r, i


def canonical_vertices(task_path):
    """(468, 3) canonical face mesh vertices (cm) read from the Face Landmarker bundle
    (GeometryPipelineMetadata.canonical_mesh -> Mesh3d.vertex_buffer: x y z u v per vertex)."""

    def fields(b):
        i = 0
        while i < len(b):
            k, i = _varint(b, i)
            f, w = k >> 3, k & 7
            if w == 0:
                v, i = _varint(b, i)
            elif w == 1:
                v, i = b[i:i + 8], i + 8
            elif w == 2:
                n, i = _varint(b, i)
                v, i = b[i:i + n], i + n
            elif w == 5:
                v, i = b[i:i + 4], i + 4
            else:
                raise ValueError(f"unsupported protobuf wire type {w}")
            yield f, w, v

    meta = zipfile.ZipFile(task_path).read("geometry_pipeline_metadata_landmarks.binarypb")
    mesh = next(v for f, w, v in fields(meta) if f == 1 and w == 2)
    vals = []
    for f, w, v in fields(mesh):
        if f == 3 and w == 5:
            vals.append(struct.unpack("<f", v)[0])
        elif f == 3 and w == 2:
            vals.extend(struct.unpack(f"<{len(v) // 4}f", v))
    return np.asarray(vals, np.float32).reshape(-1, 5)[:, :3]


def canonical5(task_path):
    v = canonical_vertices(task_path).astype(np.float64)
    return np.stack([v[r].mean(0) for r in HEAD5_REGIONS])


def head_centre_fit(pose, pts, canon5):
    """Weak-perspective fit of the canonical 5 points, rotated by the head pose, to the image points
    -> head-centre position (t_x / s, t_y / s, -log s)."""
    rq = np.einsum("nij,kj->nki", _rot_from_euler(pose), canon5)
    a = np.stack([rq[..., 0], -rq[..., 1]], -1)
    pxy = pts[..., :2]
    w = np.full((1, 5, 1), 0.2)
    am, pm = (a * w).sum(1, keepdims=True), (pxy * w).sum(1, keepdims=True)
    ac, pc = a - am, pxy - pm
    s = np.clip((w * ac * pc).sum((1, 2)) / ((w * ac ** 2).sum((1, 2)) + 1e-9), 1e-6, None)[:, None]
    t = pm[:, 0] - s * am[:, 0]
    return np.concatenate([t / causal_ema(s), -np.log(s)], 1)


def head5_block(pose, pts, valid, canon5):
    """pose (n, 3) deg, pts (n, 5, 3) with y in units of the frame width, valid (n,) -> (n, 40) causal features
    (feature set "head5,acc,trfit,px" of training)."""
    c = pts.mean(1)
    scale = np.linalg.norm(pts[:, :, :2] - c[:, None, :2], axis=2).mean(1, keepdims=True) + 1e-6
    lmk = ((pts - c[:, None]) / scale[:, :, None]).reshape(len(pts), -1)
    tr = c / causal_ema(scale)

    def d(x):
        return np.diff(np.concatenate([x[:1], x]), axis=0) * FPS

    vel, tvel = d(pose), d(tr)
    blocks = [pose - causal_ema(pose), vel, tr - causal_ema(tr), tvel, lmk - causal_ema(lmk)]
    blocks += [d(_causal_mean3(vel)), d(_causal_mean3(tvel))]
    tf = head_centre_fit(pose, pts, canon5)
    blocks += [tf - causal_ema(tf), d(tf)]
    blocks.append(valid.astype(np.float32)[:, None])
    return np.nan_to_num(np.concatenate(blocks, 1)).astype(np.float32)


def _crop_square(img, cx, cy, size):
    h, w = img.shape[:2]
    size = int(max(32, min(size, h, w)))
    x = int(np.clip(cx - size / 2, 0, w - size))
    y = int(np.clip(cy - size / 2, 0, h - size))
    return img[y:y + size, x:x + size]


class FrameFeaturizer:
    """Per-frame raw measurements of one person (landmarks, head rotation, optical flow), in arrival order.

    ``add(bgr)`` must be called once per 25 Hz frame. ``features(start)`` returns the model input of frames
    ``start ..`` (before normalisation). Only the first face found by MediaPipe is used.
    """

    def __init__(self, face_model_path):
        import mediapipe as mp
        self._mp = mp
        opts = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(face_model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO, num_faces=1,
            output_facial_transformation_matrixes=True)
        self.landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(opts)
        self.canon5 = canonical5(face_model_path)
        self.dis_low = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.dis_high = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self.last_ms = -1
        self.reset()

    def reset(self):
        self.pose, self.pts, self.valid, self.flows, self.flowhrs = [], [], [], [], []
        self.last_pose, self.last_pts = np.zeros(3), np.zeros((5, 3))
        self.last_lm = self.fixed_crop = self.smooth_box = self.last_box = None
        self.prev_flow = self.prev_hr = None
        # MediaPipe's VIDEO mode needs increasing time stamps: a new stream continues after the last one
        self.ms_base = self.last_ms + 1000 if self.last_ms >= 0 else 0

    def close(self):
        self.landmarker.close()

    def __len__(self):
        return len(self.valid)

    def _flow(self, gray, lm, w, h):
        """Coarse flow (fixed crop around the first face, 240 px, 3x3 cells + median) and fine flow
        (smoothed head box, 256 px, 4x4 cells + median), in face heights per second."""
        if self.fixed_crop is None and lm is not None:
            x1, x2 = lm[234].x * w, lm[454].x * w
            y1, y2 = lm[10].y * h, lm[152].y * h
            side = max(abs(x2 - x1) * 3.5, abs(y2 - y1) * 2.5, 100)
            self.fixed_crop = ((x1 + x2) / 2, (y1 + y2) / 2, side)
            self.prev_flow = None
        cx, cy, side = self.fixed_crop if self.fixed_crop is not None else (w / 2, h / 2, min(w, h))
        size = int(max(32, min(side, h, w)))
        x0 = int(np.clip(cx - size / 2, 0, w - size))
        y0 = int(np.clip(cy - size / 2, 0, h - size))
        g = cv2.resize(gray[y0:y0 + size, x0:x0 + size], (240, 240), interpolation=cv2.INTER_AREA)
        flow = self.dis_low.calc(self.prev_flow, g, None) if self.prev_flow is not None else None
        if lm is not None:
            raw = np.array([(lm[234].x + lm[454].x) * w / 2, (lm[10].y + lm[152].y) * h / 2,
                            (lm[152].y - lm[10].y) * h * 1.5])
            self.smooth_box = raw if self.smooth_box is None else raw / 60 + self.smooth_box * 59 / 60
        bx = self.smooth_box if self.smooth_box is not None else np.array([w / 2, h / 2, min(w, h) / 2])
        hg = cv2.resize(_crop_square(gray, *bx), (256, 256), interpolation=cv2.INTER_AREA)
        hr = np.zeros(FLOWHR_DIM, np.float32)
        if self.prev_hr is not None:
            hflow = self.dis_high.calc(self.prev_hr, hg, None)
            face = 256 / 1.5
            edges = np.linspace((256 - face) / 2, (256 + face) / 2, 5).round().astype(int)
            for i in range(4):
                for j in range(4):
                    cell = hflow[edges[i]:edges[i + 1], edges[j]:edges[j + 1]]
                    hr[2 * (4 * i + j):2 * (4 * i + j) + 2] = cell.reshape(-1, 2).mean(0) / face
            hr[-2:] = np.median(hflow.reshape(-1, 2), 0) / face
        f = np.zeros(FLOW_DIM, np.float32)
        if flow is not None:
            if lm is not None:
                self.last_box = np.array([min(lm[234].x, lm[454].x) * w - x0, min(lm[10].y, lm[152].y) * h - y0,
                                          max(lm[234].x, lm[454].x) * w - x0,
                                          max(lm[10].y, lm[152].y) * h - y0]) * 240 / size
            bx1, by1, bx2, by2 = self.last_box if self.last_box is not None else (60, 60, 180, 180)
            fh = max(by2 - by1, 8.)
            xe = np.linspace(bx1, bx2, 4).round().astype(int).clip(0, 239)
            ye = np.linspace(by1, by2, 4).round().astype(int).clip(0, 239)
            for i in range(3):
                for j in range(3):
                    cell = flow[ye[i]:max(ye[i + 1], ye[i] + 1), xe[j]:max(xe[j + 1], xe[j] + 1)]
                    f[2 * (3 * i + j):2 * (3 * i + j) + 2] = cell.reshape(-1, 2).mean(0) / fh
            f[18:] = np.median(flow.reshape(-1, 2), 0) / fh
        self.prev_flow, self.prev_hr = g, hg
        return f * FPS, hr * FPS

    def add(self, bgr, time_ms=None):
        """One 25 Hz frame (BGR uint8). -> dict(face=bool, box=[x0, y0, x1, y1] normalised or None)."""
        h, w = bgr.shape[:2]
        ms = self.ms_base + int(time_ms) if time_ms is not None else self.last_ms + 40
        ms = max(self.last_ms + 1, ms)
        self.last_ms = ms
        mp = self._mp
        res = self.landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), ms)
        ok = bool(res.face_landmarks)
        box = None
        if ok:
            lm = res.face_landmarks[0]
            pose = euler_deg(np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)[:3, :3][None])[0]
            pts = np.array([[np.mean([lm[j].x for j in ids]), np.mean([lm[j].y for j in ids]),
                             np.mean([lm[j].z for j in ids])] for ids in HEAD5_REGIONS])
            self.last_pose, self.last_pts, self.last_lm = pose, pts, lm
            xs, ys = [p.x for p in lm], [p.y for p in lm]
            box = [min(xs), min(ys), max(xs), max(ys)]
        else:
            pose, pts = self.last_pose, self.last_pts
        f, hr = self._flow(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), self.last_lm if ok else None, w, h)
        self.pose.append(np.asarray(pose, np.float64).copy())
        q = np.asarray(pts, np.float64).copy()
        q[:, 1] *= h / w  # y in units of the frame width, as x ("px")
        self.pts.append(q)
        self.valid.append(ok)
        self.flows.append(f)
        self.flowhrs.append(hr)
        return dict(face=ok, box=box)

    def features(self, start=0):
        """(n - start, 94) features of frames start.. (head5 block computed over the preceding HISTORY frames)."""
        h0 = max(0, start - HISTORY)
        head = head5_block(np.asarray(self.pose[h0:]), np.asarray(self.pts[h0:]), np.asarray(self.valid[h0:]),
                           self.canon5)[start - h0:]
        return np.concatenate([head, np.asarray(self.flows[start:]), np.asarray(self.flowhrs[start:])], 1)


def default_face_model():
    """Path of MediaPipe's face_landmarker.task (downloaded once into the cache; Apache-2.0)."""
    from .hub import face_landmarker_path
    return face_landmarker_path()


