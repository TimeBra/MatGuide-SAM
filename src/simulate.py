import cv2
import numpy as np


def simulate(seed, dense, size=320):
    rng = np.random.default_rng(seed)
    u = rng.uniform
    shape = (size, size)
    y, x = np.indices(shape, dtype=np.float32)

    def noise(n):
        return cv2.resize(rng.standard_normal((n, n)).astype(np.float32), shape[::-1],
                          interpolation=cv2.INTER_CUBIC)

    def blur(a, sigma):
        return cv2.GaussianBlur(a.astype(np.float32), (0, 0), sigma)

    def artifact(a, strength):
        for _ in range(rng.integers(1, 5)):
            ends = rng.integers(0, size, (2, 2))
            cv2.line(a, tuple(ends[0]), tuple(ends[1]), float(u(-strength, strength)), int(rng.integers(1, 4)))
        return a

    if dense:
        # Deformed Voronoi interiors separated by variable-width interfaces.
        n = rng.integers(9, 95)
        bend = u(1, 9)
        xx, yy = x + bend * noise(6), y + bend * noise(6)
        best = np.full(shape, np.inf, dtype=np.float32)
        ids = np.zeros(shape, np.uint8)
        for i, (a, b) in enumerate(u(0, size, (n, 2)).astype(np.float32)):
            dist = (xx-a)**2 + (yy-b)**2
            ids[dist < best] = i
            np.minimum(dist, best, out=best)
        edges = cv2.morphologyEx(ids, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
        width = u(.032, .085) * size / np.sqrt(n)
        mask = dist > width * np.clip(1 + .23*noise(9), .45, 1.7)
        phase = (mask * (1. + rng.normal(0, .14, n)[ids])).astype(np.float32)
        angle = u(0, np.pi)
        scratches = np.cos((x*np.cos(angle) + y*np.sin(angle)) * u(.3, 1.3))
        phase += u(0, .16) * scratches + u(0, .14) * noise(90)
    else:
        blobs = np.zeros(shape, np.uint8)
        radius = u(6, 37)
        count = max(3, int(u(.055, .44) * size**2 / (np.pi * radius**2)))
        for _ in range(count):
            center = tuple(rng.integers(0, size, 2))
            axes = (int(radius*u(.6, 1.4)), int(radius*u(.5, 1.35)))
            angle = u(0, 180)
            if u() < .78:
                cv2.ellipse(blobs, center, axes, angle, 0, 360, 1, -1)
            else:
                rect = (tuple(map(float, center)), tuple(2*r for r in axes), angle)
                cv2.fillConvexPoly(blobs, cv2.boxPoints(rect).astype(np.int32), 1)
        mask = blobs > 0
        dist = cv2.distanceTransform(blobs, cv2.DIST_L2, 5)
        rim = np.exp(-dist / u(1., 5.))
        phase = (mask * (u(.22, 1.1) + u(.0, 1.35)*rim + .09*noise(12))).astype(np.float32)
        phase -= u(0, .85) * np.roll(blur(blobs, u(2, 6)), 4, axis=0) * ~mask
    phase += artifact(np.zeros_like(phase), .8) + u(.01, .17)*noise(4)
    phase = blur(phase, u(.5, 2.1)) + u(.015, .17)*noise(size)
    sign = -1 if u() < .3 else 1
    gray = u(90, 160) + sign*u(45, 165)*(phase - phase.mean())
    return np.clip(gray, 0, 255).astype(np.uint8), mask


def simulate_interfaces(seed, size=384):
    """A thin interface can be surrounded by a much wider etched band."""
    rng = np.random.default_rng(seed)
    u = rng.uniform
    def texture(n):
        return cv2.resize(rng.standard_normal((n, n)).astype(np.float32), (size, size),
                          interpolation=cv2.INTER_CUBIC)
    y, x = np.indices((size, size), dtype=np.float32)
    count = rng.integers(8, 70)
    length = size/np.sqrt(count)
    amplitude = u(.02, .10)*length
    xx, yy = x+amplitude*texture(8), y+amplitude*texture(8)
    ids = np.zeros_like(x, np.uint8)
    best = np.full_like(x, np.inf)
    for i, (a, b) in enumerate(u(0, size, (count, 2)).astype(np.float32)):
        d = (xx-a)**2 + (yy-b)**2
        ids[d<best] = i
        np.minimum(d, best, out=best)
    edge = cv2.morphologyEx(ids, cv2.MORPH_GRADIENT, np.ones((3,3),np.uint8))
    dist = cv2.distanceTransform((edge==0).astype(np.uint8), cv2.DIST_L2, 5)
    width = u(.018, .055)*length*np.clip(1+.35*texture(9), .5, 2)
    gt = dist+.8 > width
    etched = np.exp(-((dist+.5)/(width*u(1.2,3.2)))**2)
    field = 1-etched - .28*(~gt)
    field += rng.normal(0,.08,count).astype(np.float32)[ids]+.10*texture(4)
    angle = u(0,np.pi)
    field += u(.01,.12)*np.sin((x*np.sin(angle)+y*np.cos(angle))*u(.25,1.4))
    for _ in range(rng.integers(2, 65)):
        center = tuple(rng.integers(0, size, 2))
        cv2.circle(field,center,int(rng.integers(1,7)),u(-.45,.4),-1)
    for _ in range(rng.integers(2, 12)):
        a, b = rng.integers(0, size, (2,2))
        cv2.line(field, tuple(a), tuple(b), u(-.25,.55), int(rng.integers(1,3)))
    field = cv2.GaussianBlur(field, (0,0), u(.4,2.1)) + u(.03,.17)*texture(size)
    gray = np.clip(u(0,75) + field*u(105,190),0,255).astype(np.uint8)
    if u() < .35:
        left, top = rng.integers([0,0],[size-150,size-40])
        cv2.rectangle(gray,(left,top),(left+143,top+33),255,-1)
        cv2.putText(gray,'100 um',(left+5,top+25),cv2.FONT_HERSHEY_SIMPLEX,.9,0,2)
        cv2.line(gray,(left,top-5),(left+143,top-5),0,2)
    return gray, gt
