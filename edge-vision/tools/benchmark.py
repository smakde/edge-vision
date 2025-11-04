import argparse, time, cv2

parser = argparse.ArgumentParser()
parser.add_argument('--video', type=str, default='data/sample.mp4')
args = parser.parse_args()

cap = cv2.VideoCapture(args.video)
if not cap.isOpened():
    print(f'Cannot open {args.video}'); exit(1)

frames=0; t0=time.time()
while True:
    ok, _ = cap.read()
    if not ok: break
    frames+=1
elapsed=time.time()-t0
fps = frames/elapsed if elapsed>0 else 0.0
print(f'Frames: {frames}, Time: {elapsed:.2f}s, FPS: {fps:.2f}')
cap.release()
