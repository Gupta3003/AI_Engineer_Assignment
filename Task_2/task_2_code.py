import cv2
import numpy as np
import os
from glob import glob

INPUT_FOLDER = "task_2_input"
OUTPUT_FOLDER = "task_2_output"
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

def detect_changes(before_path, after_path, output_path):
    before = cv2.imread(before_path)
    after = cv2.imread(after_path)

    diff = cv2.absdiff(before, after)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 35, 255, cv2.THRESH_BINARY)

    kernel = np.ones((5,5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in contours:
        x,y,w,h = cv2.boundingRect(cnt)
        cv2.rectangle(after, (x,y), (x+w, y+h), (0,0,255), 3)

    cv2.imwrite(output_path, after)


def main():
    before_files = glob(f"{INPUT_FOLDER}/*.jpg")

    for before in before_files:
        if "~2" in before: 
            continue
        base = os.path.basename(before).replace(".jpg", "")
        after = f"{INPUT_FOLDER}/{base}~2.jpg"

        if not os.path.exists(after):
            print("No pair for", before)
            continue

        output_file = f"{OUTPUT_FOLDER}/{base}~3.jpg"
        detect_changes(before, after, output_file)
        print("Saved:", output_file)


if __name__ == "__main__":
    main()
