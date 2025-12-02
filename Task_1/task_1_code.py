import cv2
import numpy as np
import os
from glob import glob

INPUT_FOLDER = "task_1_input"
OUTPUT_FOLDER = "task_1_output"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def align_and_overlay(thermal_path, rgb_path, output_path):
    thermal = cv2.imread(thermal_path)
    rgb = cv2.imread(rgb_path)

    thermal_gray = cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY)
    rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(5000)
    kp1, des1 = orb.detectAndCompute(thermal_gray, None)
    kp2, des2 = orb.detectAndCompute(rgb_gray, None)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda x: x.distance)[:200]

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC)

    aligned_thermal = cv2.warpPerspective(thermal, H, (rgb.shape[1], rgb.shape[0]))

    overlay = cv2.addWeighted(rgb, 0.6, aligned_thermal, 0.4, 0)

    cv2.imwrite(output_path, overlay)


def main():
    thermal_files = glob(f"{INPUT_FOLDER}/*_T.JPG")

    for thermal_file in thermal_files:
        filename = os.path.basename(thermal_file)
        base = filename.replace("_T.JPG", "")

        # Search any matching RGB candidate that shares same prefix
        possible_rgb = glob(f"{INPUT_FOLDER}/{base}_*.JPG")

        # Filter out the thermal images
        possible_rgb = [f for f in possible_rgb if "_T.JPG" not in f]

        if not possible_rgb:
            print(f"No RGB match for: {thermal_file}")
            continue

        rgb_file = possible_rgb[0]  # Best match

        print(f"Matching: {filename} -> {os.path.basename(rgb_file)}")

        out_file = f"{OUTPUT_FOLDER}/{base}_AT.JPG"
        align_and_overlay(thermal_file, rgb_file, out_file)
        print("Saved:", out_file)



if __name__ == "__main__":
    main()
