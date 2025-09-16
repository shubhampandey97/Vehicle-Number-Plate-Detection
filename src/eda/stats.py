# import glob

# def get_stats(train=True):
#     if train:
#         # mask = r'images/train/*. [jp] [np]g'
#         mask = r'D:\Guvi\Projects\major\Detection\Traffic Dataset\images\train\*. [jp] [np]g'

#     else:
#         # mask = r'images/val/*. [jp] [np]g'
#         mask = r'D:\Guvi\Projects\major\Detection\Traffic Dataset\images\val\*. [jp] [np]g'

#     class_names = ["Car", "Number Plate", "Blur Number Plate", "Two Wheeler", "Auto", "Bus", "Truck"]
#     hist = [0, 0, 0, 0, 0, 0, 0]
#     num_images = 0

#     for image_file in glob.glob(mask):
#         label_file = image_file.replace('images', 'labels').replace('.jpg','.txt')
#         label_file = label_file.replace('.png','.txt')
#         num_images = num_images + 1

#         with open(label_file, 'r') as f:
#             bboxes = []
#             labels = []
#             label_lines = f.readlines()
#             for label_line in label_lines:
#                 label = int(label_line[0])
#                 hist[label] = hist[label]+1

#     print("Number of images:", num_images)
#     for c in enumerate(class_names):

#         print(c[1], ":", hist[c[0]])

# print("Training set stats\n")
# get_stats(True)

# print("\nValidation set stats\n")
# get_stats(False)

import glob
import os

def get_stats(train=True):
    if train:
        img_dir = r'D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\dataset\images\train'
    else:
        img_dir = r'D:\Guvi\Projects\major\NUMBER_PLATE_DETECTION\dataset\images\val'

    class_names = ['Bike', 'Bus', 'Car', 'Number plate', 'Person', 'Truck']
    hist = [0, 0, 0, 0, 0, 0]
    num_images = 0

    # Match both .jpg and .png files
    image_files = glob.glob(os.path.join(img_dir, '*.jpg')) + glob.glob(os.path.join(img_dir, '*.png'))

    for image_file in image_files:
        label_file = image_file.replace('images', 'labels').replace('.jpg','.txt').replace('.png','.txt')
        if not os.path.exists(label_file):
            continue
        num_images += 1

        with open(label_file, 'r') as f:
            label_lines = f.readlines()
            for label_line in label_lines:
                label = int(label_line[0])
                hist[label] += 1

    print("Number of images:", num_images)
    for idx, name in enumerate(class_names):
        print(f"{name} :", hist[idx])

print("Training set stats\n")
get_stats(True)

print("\nValidation set stats\n")
get_stats(False)

