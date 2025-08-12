# """
# Converting Annotated, Predicted Object Labels to Global Coordinates (In original orthophoto coordinate system)
# """

# import os
# # Function to read YOLOv9 label save_to and convert to pixel coordinates
# def read_yolo_labels(label_file, image_width, image_height):
#     with open(label_file, 'r') as f:
#         labels = []
#         for line in f:
#             parts = line.strip().split()
#             class_id = int(parts[0])
#             center_x = float(parts[1]) * image_width
#             center_y = float(parts[2]) * image_height
#             width = float(parts[3]) * image_width
#             height = float(parts[4]) * image_height
#             conf_score = float(parts[5])  # Extract the confidence score
#             labels.append((class_id, center_x, center_y, width, height, conf_score))
#         return labels

# # save_to = open('predicted_object_labels_v9gelanc.txt', 'w')
# # save_to = open(r'D:\Dev\Dengue-Breeding-Site-Identification\resources\ClassifierOutput\Object Detection\YOLO-v9c\my_predicted_object_labels_v9gelanc.txt', 'w')
# # labels_dir = r'D:\Dev\Dengue-Breeding-Site-Identification\resources\Objects\detect\my-exp\labels'

# save_to = open(r'D:\Dev\Dengue-Breeding-Site-Identification\resources\ClassifierOutput\Object Detection\ObjectTruth\objectLabels.txt', 'w')
# labels_dir = r'D:\Dev\Dengue-Breeding-Site-Identification\resources\ClassifierOutput\Object Detection\ObjectTruth\labels'
# # iterate over yolov9 labels gt_test_yolov9/labels
# for label_file in os.listdir(labels_dir):
#     image_width, image_height = 512, 512
#     # print("Found file:", label_file)
#     # x, y = map(float, label_file.split('_')[2].split('-')[1:3])
#     # print(label_file.split('_')[2].replace('.txt', '').split('-')[1:3])
#     x, y = map(float, [label_file.split('_')[3], label_file.split('_')[4].replace('.txt', '')])

#     label_path = os.path.join(labels_dir, label_file)
#     object_labels = read_yolo_labels(label_path, image_width, image_height)
#     # iterate over object labels
#     for label in object_labels:
#         class_id, center_x, center_y, width, height, conf_score = label
#         if conf_score < 0.14:
#             continue
#         # now split the label save_to
#         center_x = center_x + x
#         center_y = center_y + y
#         save_to.write(f"{class_id} {center_x} {center_y} {width} {height}\n")

# save_to.close()


#  ------------------for ground truth-----------------------------------


"""
Converting Annotated, Predicted Object Labels to Global Coordinates (In original orthophoto coordinate system)
"""

import os
# Function to read YOLOv9 label save_to and convert to pixel coordinates
def read_yolo_labels(label_file, image_width, image_height):
    with open(label_file, 'r') as f:
        labels = []
        for line in f:
            parts = line.strip().split()
            class_id = int(parts[0])
            center_x = float(parts[1]) * image_width
            center_y = float(parts[2]) * image_height
            width = float(parts[3]) * image_width
            height = float(parts[4]) * image_height
            # conf_score = float(parts[5])  # Extract the confidence score
            labels.append((class_id, center_x, center_y, width, height))
        return labels

# save_to = open('predicted_object_labels_v9gelanc.txt', 'w')
# save_to = open(r'D:\Dev\Dengue-Breeding-Site-Identification\resources\ClassifierOutput\Object Detection\YOLO-v9c\my_predicted_object_labels_v9gelanc.txt', 'w')
# labels_dir = r'D:\Dev\Dengue-Breeding-Site-Identification\resources\Objects\detect\my-exp\labels'

save_to = open(r'D:\Dev\Dengue-Breeding-Site-Identification\resources\ClassifierOutput\Object Detection\MyGroundTruth\objectLabels.txt', 'w')
labels_dir = r'D:\Dev\Dengue-Breeding-Site-Identification\resources\ClassifierOutput\Object Detection\MyGroundTruth\segmentation_files'
# iterate over yolov9 labels gt_test_yolov9/labels
for label_file in os.listdir(labels_dir):
    image_width, image_height = 512, 512
    # x, y = map(float, [label_file.split('_')[3], label_file.split('_')[4].replace('.txt', '')])
    x, y = map(float, [label_file.split('_')[5], label_file.split('_')[6]])

    label_path = os.path.join(labels_dir, label_file)
    object_labels = read_yolo_labels(label_path, image_width, image_height)
    # iterate over object labels
    for label in object_labels:
        class_id, center_x, center_y, width, height = label
        # if conf_score < 0.14:
        #     continue
        # now split the label save_to
        center_x = center_x + x
        center_y = center_y + y
        save_to.write(f"{class_id} {center_x} {center_y} {width} {height}\n")

save_to.close()
