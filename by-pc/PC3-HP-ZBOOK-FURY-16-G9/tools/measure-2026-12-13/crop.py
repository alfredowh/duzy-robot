import sys, cv2
P = "/home/eeschner/.claude/jobs/5a522b00/tmp/measure/phone"
name, x0, y0, x1, y1 = sys.argv[1], *map(int, sys.argv[2:6]); step = int(sys.argv[6]) if len(sys.argv) > 6 else 50
img = cv2.imread(f"{P}/{name}_und.png")[y0:y1, x0:x1].copy()
for x in range((x0 // step + 1) * step, x1, step):
    cv2.line(img, (x - x0, 0), (x - x0, y1 - y0), (0, 255, 255), 1)
    if x % (2 * step) == 0: cv2.putText(img, str(x), (x - x0 + 2, 14), 0, 0.45, (0, 255, 255), 1)
for y in range((y0 // step + 1) * step, y1, step):
    cv2.line(img, (0, y - y0), (x1 - x0, y - y0), (0, 255, 255), 1)
    if y % (2 * step) == 0: cv2.putText(img, str(y), (2, y - y0 - 3), 0, 0.45, (0, 255, 255), 1)
cv2.imwrite(f"{P}/{name}_crop_{x0}_{y0}.jpg", img)
print(f"{P}/{name}_crop_{x0}_{y0}.jpg")
