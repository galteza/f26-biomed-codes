import argparse
import cv2

parser = argparse.ArgumentParser(description="Image stitching")
parser.add_argument("file1", help="File 1")
parser.add_argument("file2", help="File 2")
parser.add_argument("file3", help="File 3")
args = parser.parse_args()

# 1. Load all three images (raw, unpadded)
images = [
    cv2.imread(args.file1),
    cv2.imread(args.file2),
    cv2.imread(args.file3)
]

# Check for loading errors
if any(img is None for img in images):
    print("Error: One or more image files could not be read.")
    exit(1)

# Disable buggy OpenCL drivers/GPU offload
cv2.ocl.setUseOpenCL(False)

# 2. Initialize the Stitcher
# Use cv2.Stitcher_SCANS for flat document/screen scans, 
# or cv2.Stitcher_PANORAMA for typical scene photos.
stitcher = cv2.Stitcher.create(cv2.Stitcher_SCANS)

# 3. Stitch in a single call
status, stitched = stitcher.stitch(images)

cv2.putText(stitched,"282658015",(50,50),cv2.FONT_HERSHEY_PLAIN,3,(255,255,255),5)

if status == cv2.Stitcher_OK:
    cv2.namedWindow("Stitched Result", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Stitched Result", 960, 540)
    cv2.imshow("Stitched Result", stitched)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print(f"Stitching failed with status code: {status}")