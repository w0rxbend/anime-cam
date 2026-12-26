"""Face alignment helpers: the Python reference for the crops the C++ pipeline must reproduce.

All images are OpenCV BGR uint8 (H,W,3). lm5 is a (5,2) float array in image
pixel coordinates, SCRFD order: [left_eye, right_eye, nose, mouth_left,
mouth_right] where "left" is the left side of the IMAGE (subject's right eye).

Every crop function returns (crop, M) where M is the 2x3 float64 affine that
maps ORIGINAL IMAGE coords -> CROP coords (the matrix passed to cv2.warpAffine).
paste_back() inverts it.

  ffhq_crop(img, lm5, size, scale=1.0)   facexlib/GFPGAN FFHQ-512 5-point template
  dctnet_crop(img, lm5)                  official DCT-Net warp_and_crop_face(ratio=0.75,
                                         default_square=True, 288x288), white border
  paste_back(frame, stylized, M, mask=None)
  ellipse_mask(size, ...)                feathered elliptical alpha, float32 0..1
"""
import numpy as np
import cv2

# facexlib FaceRestoreHelper template for face_size=512 (template_3points=False)
FFHQ_512 = np.array([[192.98138, 239.94708], [318.90277, 240.1936],
                     [256.63416, 314.01935], [201.26117, 371.41043],
                     [313.08905, 371.15118]], dtype=np.float64)

# DCT-Net: source/mtcnn_pytorch/src/align_trans.py REFERENCE_FACIAL_POINTS (96x112, dx=dy=1)
_DCT_REF_96x112 = np.array([[30.29459953, 51.69630051], [65.53179932, 51.50139999],
                            [48.02519989, 71.73660278], [33.54930115, 92.3655014],
                            [62.72990036, 92.20410156]], dtype=np.float64) + 1.0
DCTNET_SIZE = 288
DCTNET_RATIO = 0.75


def dctnet_ref_points(size=DCTNET_SIZE, ratio=DCTNET_RATIO):
    """Reference 5 points in the size x size DCT-Net head crop.

    get_reference_facial_points(default_square=True): 96x112 -> 112x112 by adding
    (112-96)/2 = 8 px to x. Then warp_and_crop_face does
    ref = (ref - 56) * ratio + 56 ; ref *= size / 112.
    """
    ref = _DCT_REF_96x112.copy()
    ref[:, 0] += 8.0
    ref = (ref - 56.0) * ratio + 56.0
    return ref * (size / 112.0)


def umeyama(src, dst):
    """4-DoF similarity (rotation, uniform scale, translation; no reflection)
    least-squares mapping src -> dst. Returns 2x3 float64."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    n = src.shape[0]
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    cov = dc.T @ sc / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(2)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[1, 1] = -1
    R = U @ S @ Vt
    var_s = (sc ** 2).sum() / n
    s = np.trace(np.diag(D) @ S) / var_s
    t = mu_d - s * R @ mu_s
    return np.hstack([s * R, t[:, None]])


def invert(M):
    return cv2.invertAffineTransform(np.asarray(M, np.float64))


def ffhq_template(size, scale=1.0):
    """FFHQ template for an output of size x size. scale<1 shrinks the face
    around the crop centre (zoom out: more hair / chin / neck); scale>1 zooms in."""
    t = FFHQ_512 * (size / 512.0)
    c = size / 2.0
    return (t - c) * scale + c


def ffhq_crop(img, lm5, size=512, scale=1.0, border=cv2.BORDER_REFLECT_101,
              interp=None):
    """Similarity-aligned FFHQ-style crop. Returns (crop BGR uint8, M 2x3)."""
    M = umeyama(lm5, ffhq_template(size, scale))
    if interp is None:
        # downscaling a large face with plain bilinear aliases; use AREA then
        s = np.sqrt(abs(np.linalg.det(M[:, :2])))
        interp = cv2.INTER_AREA if s < 0.6 else cv2.INTER_LINEAR
    if interp == cv2.INTER_AREA:
        # warpAffine has no true area filter: pre-shrink by integer-ish factor
        s = np.sqrt(abs(np.linalg.det(M[:, :2])))
        f = max(s * 1.5, 1e-3)
        if f < 1.0:
            dsz = (max(1, int(round(img.shape[1] * f))), max(1, int(round(img.shape[0] * f))))
            small = cv2.resize(img, dsz, interpolation=cv2.INTER_AREA)
            # exact pixel-centre-correct compensation for cv2.resize
            fx = small.shape[1] / img.shape[1]
            fy = small.shape[0] / img.shape[0]
            A = np.array([[1 / fx, 0, 0.5 / fx - 0.5], [0, 1 / fy, 0.5 / fy - 0.5], [0, 0, 1]])
            M2 = (np.vstack([M, [0, 0, 1]]) @ A)[:2]
            crop = cv2.warpAffine(small, M2, (size, size), flags=cv2.INTER_LINEAR,
                                  borderMode=border)
            return crop, M
        interp = cv2.INTER_LINEAR
    crop = cv2.warpAffine(img, M, (size, size), flags=interp, borderMode=border)
    return crop, M


def dctnet_crop(img, lm5, size=DCTNET_SIZE, ratio=DCTNET_RATIO):
    """Official DCT-Net head crop: similarity transform to dctnet_ref_points(),
    cv2.warpAffine bilinear, borderValue white (255,255,255). Returns (crop, M).

    NOTE the official pipeline feeds the head model `head_img[:, :, ::-1]` where
    head_img is cropped from an RGB frame, i.e. the model consumes BGR, raw
    0..255 float, NHWC. Since this function works on BGR images, the returned
    crop can be fed as-is (as float32) to the head model.
    """
    M = dctnet_matrix(lm5, size, ratio)
    crop = cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR,
                          borderValue=(255, 255, 255))
    return crop, M


def dctnet_matrix(lm5, size=DCTNET_SIZE, ratio=DCTNET_RATIO):
    """frame->crop 2x3 matrix exactly as the official code computes it.

    matlab_cp2tform.findNonreflectiveSimilarity() least-squares fits the
    INVERSE map (crop/reference -> image, residual measured in image pixels)
    and then inverts it. That is NOT the same matrix as the forward Umeyama fit
    image->reference (differs by several px for non-frontal faces), so the C++
    port must do the same: Minv = similarity_fit(ref -> lm5); M = inverse(Minv).
    Everything is done in float32 like the reference (cv2 gets a float32 tfm)."""
    Minv = umeyama(dctnet_ref_points(size, ratio).astype(np.float32), np.float32(lm5))
    M = invert(Minv)
    return M.astype(np.float32).astype(np.float64)


def ellipse_mask(size, rx=0.42, ry=0.46, cy=0.5, cx=0.5, feather=0.10):
    """Feathered elliptical alpha (float32, HxW, 0..1) for a size x size crop.
    rx/ry are the half-axes of the alpha=0.5 contour as a fraction of size;
    feather is the half-width of the soft edge as a fraction of size. With the
    defaults alpha is exactly 0 on the crop border, so no seam is visible."""
    if isinstance(size, int):
        h = w = size
    else:
        h, w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx + 0.5 - cx * w) / (rx * w)
    ny = (yy + 0.5 - cy * h) / (ry * h)
    r = np.sqrt(nx * nx + ny * ny)                # 1.0 on the ellipse
    f = feather / min(rx, ry)
    a = np.clip((1.0 + f - r) / (2.0 * f), 0.0, 1.0)
    return (a * a * (3.0 - 2.0 * a)).astype(np.float32)   # smoothstep


def paste_back(frame, stylized_crop, M, mask=None, interp=cv2.INTER_LINEAR):
    """Inverse-warp stylized_crop (BGR uint8 or float 0..255, any square size
    whose M maps frame->crop) into frame and alpha-blend.

    mask: float HxW (0..1) in CROP space; default ellipse_mask(crop size).
    If the stylizer ran at a different resolution than the crop M was computed
    for, resize the output to the crop size first (or scale M's rows).
    Returns a new uint8 frame."""
    h, w = frame.shape[:2]
    ch, cw = stylized_crop.shape[:2]
    if mask is None:
        mask = ellipse_mask((ch, cw))
    mask = np.asarray(mask, np.float32)
    if mask.shape[:2] != (ch, cw):
        mask = cv2.resize(mask, (cw, ch), interpolation=cv2.INTER_LINEAR)
    Minv = invert(M)
    src = np.asarray(stylized_crop, np.float32)
    warped = cv2.warpAffine(src, Minv, (w, h), flags=interp,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    a = cv2.warpAffine(mask, Minv, (w, h), flags=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)[..., None]
    out = a * warped + (1.0 - a) * frame.astype(np.float32)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def transform_points(M, pts):
    pts = np.asarray(pts, np.float64)
    return pts @ np.asarray(M)[:, :2].T + np.asarray(M)[:, 2]
