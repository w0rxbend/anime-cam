#!/usr/bin/env python3
"""DCT-Net alpha.jpg -> raw 8-bit gray head blend mask (288 x 288, row-major, 82944 bytes).

Exactly what the official cartoonize.py does before dividing by 255:
    m = cv2.imread('alpha.jpg')                      # 320x320, decoded as 3-channel BGR
    m = cv2.resize(m, (288, 288), interpolation=cv2.INTER_AREA)
    m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
The official blend is  res = m*head + (1-m)*base  with m = gray/255, where the 288x288 head
output and m are both inverse-warped into the frame (bilinear, border 0).

Dependencies: numpy, opencv-python(-headless).
usage: make_alpha.py alpha.jpg out.gray [--size 288]
"""
import argparse
import sys

import cv2


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('alpha_jpg')
    ap.add_argument('out_gray')
    ap.add_argument('--size', type=int, default=288)
    a = ap.parse_args()
    m = cv2.imread(a.alpha_jpg)
    if m is None:
        sys.exit('cannot read ' + a.alpha_jpg)
    m = cv2.resize(m, (a.size, a.size), interpolation=cv2.INTER_AREA)
    m = cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    assert m.shape == (a.size, a.size) and m.dtype.name == 'uint8'
    with open(a.out_gray, 'wb') as f:
        f.write(m.tobytes())
    print(f'wrote {a.out_gray} ({m.size} bytes, min {m.min()} max {m.max()} mean {m.mean():.2f})')
    return 0


if __name__ == '__main__':
    sys.exit(main())
