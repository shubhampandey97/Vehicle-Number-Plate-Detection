import cv2
import glob
import os
import numpy as np

# Class names and colors
class_names = ['Bike', 'Bus', 'Car', 'Number plate', 'Person', 'Truck']
object_colors = [(0,0,255), (0,255,0), (255,0,0), (255,0,255), (255,255,0), (0,255,255), (0,165,255)]

# Initialize histogram
hist = [0] * len(class_names)

# Draw polygons on image
def plot_polygon_box(image, polygons, labels):
    out_img = image.copy()
    for poly_num, poly in enumerate(polygons):
        pts = np.array(poly, np.int32).reshape((-1, 1, 2))  # shape Nx1x2
        c = int(labels[poly_num])
        cv2.polylines(out_img, [pts], isClosed=True, color=object_colors[c], thickness=2)
        # put text at top-left corner
        x_min, y_min = np.min(pts[:,0,0]), np.min(pts[:,0,1])
        cv2.putText(
            out_img,
            class_names[c],
            (x_min, y_min-5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )
    return out_img

# Make sure the output directory exists
os.makedirs('visualizations', exist_ok=True)

# Loop through all images
image_files = glob.glob(r'D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\dataset\images/*/*.jpg') + \
              glob.glob(r'D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\dataset\images/*/*.png')

for image_file in image_files:
    label_file = image_file.replace('images', 'labels').replace('.jpg','.txt').replace('.png','.txt')
    print("Processing:", image_file)
    image = cv2.imread(image_file)

    polygons = []
    labels = []

    if os.path.exists(label_file):
        with open(label_file, 'r') as f:
            label_lines = f.readlines()
            for label_line in label_lines:
                label_line = label_line.strip()
                if not label_line:
                    continue

                parts = label_line.split()
                label = int(parts[0])
                bbox_values = list(map(float, parts[1:]))

                if len(bbox_values) != 8:
                    print(f"Skipping invalid line in {label_file}: {label_line}")
                    continue

                # Convert normalized coordinates to pixel coordinates
                h, w, _ = image.shape
                polygon_pts = [(int(bbox_values[i]*w), int(bbox_values[i+1]*h)) for i in range(0,8,2)]
                polygons.append(polygon_pts)
                labels.append(label)
                hist[label] += 1

    # Draw and save the image
    result_image = plot_polygon_box(image, polygons, labels)
    output_file = image_file.replace('dataset\\images', 'eda_report\\visualizations').replace('.jpg', '.png')
    output_dir = os.path.dirname(output_file)
    os.makedirs(output_dir, exist_ok=True)
    cv2.imwrite(output_file, result_image)

print("Histogram:", hist)
