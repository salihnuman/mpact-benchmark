import os
import glob
import numpy as np
import torch
from PIL import Image

class MultiLabelDataset(object):
    def __init__(self, args, transform, pseudo_labels=None):
        self.load_type = args.load_type
        self.filter_strategy = getattr(args, 'filter_strategy', 'bce_loss')
        self.dataset_name = args.dataset
        self.data_path = args.data_path
        self.num_classes = getattr(args, 'num_classes', 20)
        
        # In multi-label, split isn't explicitly defined by standard PyTorch datasets
        # The user has images_tr and images_test in AID, but UCM has everything in Images.
        # For this adaptation pipeline, we assume all images are used, and train/val splits
        # will be handled by the dataset name (e.g. aid_source, aid_target) if necessary,
        # but the user said they will just use "all of the samples" and skip SLT.
        
        if isinstance(transform, list) and len(transform) == 2:
            self.weak_transform, self.strong_transform = transform[0], transform[1]
        else:
            self.weak_transform, self.strong_transform = transform, transform

        self.pseudo_labels = pseudo_labels
        self.selected_sample_dict = {}

        print("Loading {} dataset..".format(self.dataset_name))

        self._parseImages()

    def _parseImages(self):
        is_voc_format = any(name in self.dataset_name.lower() or name in self.data_path.lower() for name in ['voc', 'clipart', 'comic', 'watercolor'])
        is_cityscapes = any(name in self.dataset_name.lower() for name in ['cityscapes', 'foggy'])
        
        if is_cityscapes:
            # Cityscapes / Foggy Cityscapes 11-class multi-label dataset.
            # Labels are read from a pre-generated CSV produced by
            # scripts/generate_cityscapes_multilabels.py.
            # CSV format: image_path,person,car,fence,traffic_light,truck,
            #             traffic_sign,bus,motorcycle,rider,train,bicycle
            # This matches exactly DDA-MLIC's dataloaders/cars.py convention.
            CITYSCAPES_11_CLASSES = [
                'person', 'car', 'fence', 'traffic_light', 'truck',
                'traffic_sign', 'bus', 'motorcycle', 'rider', 'train', 'bicycle'
            ]

            if self.load_type in ['train', 'generate-pseudo-label', 'generate-initial-prototypes']:
                csv_split = 'train'
            else:  # val
                csv_split = 'val'

            csv_path = os.path.join(self.data_path, 'multilabels', f'{csv_split}.csv')
            if not os.path.exists(csv_path):
                raise FileNotFoundError(
                    f"Cityscapes multi-label CSV not found at {csv_path}.\n"
                    f"Please run scripts/generate_cityscapes_multilabels.py first to generate it."
                )

            import csv
            self.samples = []
            with open(csv_path, 'r') as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    img_path = row['image_path']
                    if not os.path.isabs(img_path):
                        img_path = os.path.join(self.data_path, img_path)
                    if not os.path.exists(img_path):
                        continue
                    labels = np.array(
                        [float(row[cls]) for cls in CITYSCAPES_11_CLASSES],
                        dtype=np.float32
                    )
                    image_id = os.path.splitext(os.path.basename(img_path))[0]
                    self.samples.append({
                        'index': idx,
                        'image_id': image_id,
                        'img_path': img_path,
                        'label': labels
                    })

        elif is_voc_format:
            # VOC-style dataset parsing
            VOC_CLASSES = [
                'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 
                'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 
                'train', 'tvmonitor'
            ]
            VOC_6_CLASSES = ['bicycle', 'bird', 'car', 'cat', 'dog', 'person']
            
            # Find root folder containing Annotations and JPEGImages directories
            base_dir = self.data_path
            if not (os.path.isdir(os.path.join(base_dir, 'Annotations')) and os.path.isdir(os.path.join(base_dir, 'JPEGImages'))):
                found_dirs = []
                for root, dirs, files in os.walk(self.data_path):
                    if 'Annotations' in dirs and 'JPEGImages' in dirs:
                        found_dirs.append(root)
                        break
                if len(found_dirs) > 0:
                    base_dir = found_dirs[0]
                else:
                    raise FileNotFoundError(f"Could not find VOC structure (Annotations and JPEGImages) under {self.data_path}")
            
            anno_dir = os.path.join(base_dir, 'Annotations')
            jpeg_dir = os.path.join(base_dir, 'JPEGImages')
            imagesets_main_dir = os.path.join(base_dir, 'ImageSets', 'Main')
            
            # Load list of image IDs from the splits
            image_ids = []
            split_file = None
            if os.path.exists(imagesets_main_dir):
                if self.load_type in ['train', 'generate-pseudo-label', 'generate-initial-prototypes']:
                    for name in ['train.txt', 'trainval.txt']:
                        path = os.path.join(imagesets_main_dir, name)
                        if os.path.exists(path):
                            split_file = path
                            break
                elif self.load_type == 'val':
                    for name in ['val.txt', 'test.txt']:
                        path = os.path.join(imagesets_main_dir, name)
                        if os.path.exists(path):
                            split_file = path
                            break
            
            if split_file is not None:
                with open(split_file, 'r') as f:
                    image_ids = [line.strip().split()[0] for line in f if line.strip()]
            else:
                # Fallback: glob all image files in JPEGImages
                import glob
                img_paths = glob.glob(os.path.join(jpeg_dir, '*.*'))
                for p in img_paths:
                    if p.lower().endswith(('.jpg', '.png', '.jpeg', '.tif')):
                        image_ids.append(os.path.splitext(os.path.basename(p))[0])
            
            import xml.etree.ElementTree as ET
            self.samples = []
            for idx, img_id in enumerate(image_ids):
                xml_path = os.path.join(anno_dir, f"{img_id}.xml")
                if not os.path.exists(xml_path):
                    continue
                
                # Parse XML for multi-labels
                try:
                    tree = ET.parse(xml_path)
                    root = tree.getroot()
                    if self.num_classes == 6:
                        labels = np.zeros(6, dtype=np.float32)
                        for obj in root.findall('object'):
                            name = obj.find('name').text.strip().lower()
                            if name in VOC_6_CLASSES:
                                label_idx = VOC_6_CLASSES.index(name)
                                labels[label_idx] = 1.0
                        if np.sum(labels) == 0:
                            # Skip this image as it has no instances of the 6 classes
                            continue
                    else:
                        labels = np.zeros(20, dtype=np.float32)
                        for obj in root.findall('object'):
                            name = obj.find('name').text.strip().lower()
                            if name in VOC_CLASSES:
                                label_idx = VOC_CLASSES.index(name)
                                labels[label_idx] = 1.0
                except Exception as e:
                    print(f"Error parsing XML file {xml_path}: {e}")
                    continue
                
                # Find the actual image file path
                img_path = None
                for ext in ['.jpg', '.png', '.jpeg', '.tif', '.JPG', '.PNG']:
                    path = os.path.join(jpeg_dir, f"{img_id}{ext}")
                    if os.path.exists(path):
                        img_path = path
                        break
                if img_path is None:
                    continue
                
                self.samples.append({
                    'index': idx,
                    'image_id': img_id,
                    'img_path': img_path,
                    'label': labels
                })
        else:
            # Build an image path dictionary
            images_dir = os.path.join(self.data_path, 'Images')
            import glob
            img_paths = glob.glob(os.path.join(images_dir, '**', '*.*'), recursive=True)
            
            img_dict = {}
            for p in img_paths:
                if p.lower().endswith(('.jpg', '.png', '.tif', '.jpeg')):
                    basename = os.path.basename(p)
                    name_without_ext = os.path.splitext(basename)[0]
                    img_dict[name_without_ext] = p
                    
            all_samples = []
            
            # Determine label file
            if 'AID' in self.data_path:
                label_file = os.path.join(self.data_path, 'multilabel .csv')
                delimiter = ','
            elif 'UCM' in self.data_path:
                label_file = os.path.join(self.data_path, 'multilabels', 'LandUse_Multilabeled.txt')
                delimiter = '\t'
            else:
                raise ValueError(f"Unknown dataset data path: {self.data_path}")
                
            with open(label_file, 'r', encoding='utf-8-sig') as f:
                lines = f.readlines()
                
            # skip header
            for idx, line in enumerate(lines[1:]):
                parts = line.strip().split(delimiter)
                if len(parts) < 18: continue
                
                image_id = parts[0]
                labels = np.array([float(x) for x in parts[1:]], dtype=np.float32)
                
                if image_id in img_dict:
                    all_samples.append({
                        'index': idx,
                        'image_id': image_id,
                        'img_path': img_dict[image_id],
                        'label': labels
                    })
            
            # Split logic
            self.samples = []
            if 'AID' in self.data_path:
                # AID has explicit 'images_tr' and 'images_test' folders
                for s in all_samples:
                    if self.load_type in ['train', 'generate-pseudo-label'] and 'images_tr' in s['img_path']:
                        self.samples.append(s)
                    elif self.load_type == 'val' and 'images_test' in s['img_path']:
                        self.samples.append(s)
            elif 'UCM' in self.data_path:
                # UCM has no explicit folders, we deterministically split 80/20 based on image_id
                all_samples.sort(key=lambda x: x['image_id'])
                
                import random
                rng = random.Random(42) # Fixed seed for splitting
                rng.shuffle(all_samples)
                
                split_idx = int(0.8 * len(all_samples))
                
                if self.load_type in ['train', 'generate-pseudo-label']:
                    self.samples = all_samples[:split_idx]
                elif self.load_type == 'val':
                    self.samples = all_samples[split_idx:]
            else:
                self.samples = all_samples
            
        print(f"Dataset {self.dataset_name} ({self.load_type}) size: {len(self.samples)}")
                
        self.indices = np.arange(0, len(self.samples))

        for x in self.samples:
            self.selected_sample_dict[x['image_id']] = 1

        self._update_video_list(select_all=True)

    def __len__(self):
        return len(self.selected_video_list)
    
    def _update_pseudo_labels(self, pseudo_label_dict):
        print("Updating the pseudo label dict")
        self.pseudo_labels = pseudo_label_dict.copy()

    def _update_video_list(self, select_all=True):                  # Legacy name, not really videos
        is_label_filtering = hasattr(self, 'filter_strategy') and self.filter_strategy.startswith('label_')
        self.selected_video_list = []        
        for x in self.samples:
            if not select_all and not is_label_filtering:
                if x['image_id'] in list(self.selected_sample_dict.keys()):
                    if self.selected_sample_dict[x['image_id']] == 1:
                        self.selected_video_list.append(x)
                else:
                    continue
            else:
                self.selected_video_list.append(x)

    def __getitem__(self, idx):
        sample = self.selected_video_list[idx]
        image_id = sample['image_id']
        video_label = sample['label']
        img_path = sample['img_path']

        img = Image.open(img_path).convert('RGB')
        
        weak_img = self.weak_transform(img)
        strong_img = self.strong_transform(img)

        if self.pseudo_labels is not None:
            pseudo_label = self.pseudo_labels[image_id]
            return weak_img, strong_img, torch.from_numpy(np.array(pseudo_label, dtype=np.float32)), \
                torch.from_numpy(video_label), image_id
            
        return weak_img, torch.from_numpy(video_label), image_id
