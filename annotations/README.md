# Radiologist annotations of NIH ChestX-ray14 radiographs

The annotations were made by radiologists of Tungs' Taichung MetroHarbor Hospital, Taichung, Taiwan. They refer to images of NIH ChestX-ray14, which must be downloaded from the NIH (see `../THIRD_PARTY_NOTICES.md`). The identifiers are the public ChestX-ray14 file names and patient numbers. No images and no hospital data are included.

Licence: CC BY 4.0 (`LICENSE`).

## `nih_cxr14_suspicion_grades.csv`: image-level grades

24,453 frontal radiographs of 8,165 patients, re-graded for suspicion of a soft-tissue mass or nodule in the AIGO 2019 project (called NIH-Cls in the article). One final grade is given per image.

| Column | Meaning |
| :--- | :--- |
| `image` | ChestX-ray14 file name |
| `patient_id` | ChestX-ray14 patient number (first eight characters of the file name) |
| `suspicion_grade` | 0, 1, 2 or 3 |

| Grade | Images | Definition |
| :--- | ---: | :--- |
| 0, none | 10,432 | No mass or nodule. |
| 1, low | 5,715 | Few features of a mass or nodule. Would not be called one in clinical practice but cannot be ruled out completely, for example a round or oval opacity with less than half of its circumference visible, a round opacity connected to a vessel and of similar size, or a sharply marginated dense calcified nodule (presumed granuloma). |
| 2, moderate | 5,347 | Sufficient features. Would be called a mass or nodule in clinical practice, for example a round or oval opacity with more than half of its circumference visible, or with a complete but blurred outline; mediastinal or hilar soft-tissue prominence; smooth pleural thickening of less than one third of a circle and at an angle of less than 30° to the adjacent pleura. |
| 3, high | 2,959 | Definite features, for example a round or oval opacity with a complete and sharp outline, multiple masses or nodules, a spiculated or lobulated mass or nodule, mediastinal or hilar soft-tissue prominence, smooth pleural thickening of more than one third of a circle or at an angle of more than 30°, or irregular pleural thickening. |

The definitions are translated from the Chinese annotation guide. For training a classifier, the guide recommends grade 0 as negative and grades 2 and 3 as positive.

Grades 2 and 3 include mediastinal, hilar and pleural findings, so a positive grade does not always mean a nodule in the lung. The images are not a random sample of ChestX-ray14: most images that carry its Nodule or Mass label are included, so prevalence cannot be estimated from this set. Use `patient_id` for patient-level splits.

## `nih_det_boxes.csv`: nodule boxes (NIH-Det in the article)

804 nodules on 136 radiographs of 55 patients; all 136 radiographs have grade 3.

| Column | Meaning |
| :--- | :--- |
| `image`, `patient_id` | As above |
| `nodule` | Running number within the image |
| `x1`, `y1`, `x2`, `y2` | Corners of the box in pixels of the original ChestX-ray14 image (1,024 × 1,024, origin at the top left). For another image size, multiply by size / 1,024. |
| `suspicion_grade` | Grade of the individual nodule: 2 moderate (541) or 3 high (263) |
| `zone` | Anatomical zone assigned automatically by Algorithm 1 of the article, not by a radiologist: 1 unobscured lung (631), 2 mediastinum-overlapped lung (75), 3 diaphragm-overlapped lung (85), 0 not assigned (13) |

Boxes exist only for these 136 radiographs. Other images with a grade of 2 or 3 have no boxes.

## `nih_det_images.csv`: one row per NIH-Det radiograph

| Column | Meaning |
| :--- | :--- |
| `n_nodules` | Number of boxes |
| `image_suspicion_grade` | Grade of the image in `nih_cxr14_suspicion_grades.csv` |
| `image_in_node21_generator_training` | The same image is a NODE21 nodule image, all of which were used to train the nodule generator (6 images) |
| `patient_in_node21_generator_training` | The patient has a NODE21 nodule image (8 patients, 32 images) |
| `patient_in_node21_detector_training` | A nodule-free NODE21 image of the patient, found by image matching, is in the detector training set (3 patients, 3 images) |
| `std_sx`, `std_tx`, `std_sy`, `std_ty` | Mapping between the OpenCXR-standardised image and the original, in fractions of the image size: `x_original = std_sx * x_standardised + std_tx` |

**NIH-Det is not fully independent of NODE21.** NODE21 was partly drawn from ChestX-ray14. If a model was trained on NODE21, exclude the 10 patients flagged in the two `patient_in_node21_*` columns; 45 patients, 102 images and 661 nodules remain.
