import os
import random
import pickle 
import numpy as np
import cv2

import torch
from torchvision.datasets import VOCDetection
from PIL import Image

VOC_CLASSES = (
    'aeroplane', 'bicycle', 'bird', 'boat',
    'bottle', 'bus', 'car', 'cat', 'chair',
    'cow', 'diningtable', 'dog', 'horse',
    'motorbike', 'person', 'pottedplant',
    'sheep', 'sofa', 'train', 'tvmonitor'
)

class VOCDataset(object):
    def __init__(self, args, transform, pseudo_labels=None):
        self.split_path = args.split_path
        self.load_type = args.load_type
        self.dataset_name = args.dataset
        self.data_path = args.data_path

        # transform would be a list for training.
        if self.load_type == 'train':
            self.weak_transform, self.strong_transform = transform[0], transform[1]
        else:
            self.weak_transform, self.strong_transform = transform, transform

        self.pseudo_labels = pseudo_labels
        self.selected_sample_dict = {}

        print("Loading {} dataset..".format(self.dataset_name))

        self._parseImages()

    def _parseImages(self):
        """
        Read all information of all images in the VOC dataset.
        """
        if self.dataset_name == 'voc_target':
            # Target domain strictly uses the 'val' split for both training (adaptation) and testing
            image_set = 'val'
        else:
            # Source domain (voc_source or just voc) uses 'train' for training and 'val' for testing
            image_set = 'train' if self.load_type in ["train", "generate-pseudo-label", "generate-initial-prototypes"] else 'val'
        
        # Load VOC Detection dataset
        self.voc = VOCDetection(root=self.data_path, year='2008', image_set=image_set, download=False)
        
        self.samples = []
        import xml.etree.ElementTree as ET
        
        for idx in range(len(self.voc)):
            ann_path = self.voc.annotations[idx]
            target = self.voc.parse_voc_xml(ET.parse(ann_path).getroot())
            
            image_id = target['annotation']['filename']
            # Map multi-object to a single label by taking the first object
            # In VOC, class names are in target['annotation']['object'][i]['name']
            objects = target['annotation'].get('object', [])
            if len(objects) > 0:
                class_name = objects[0]['name']
                if class_name in VOC_CLASSES:
                    class_idx = VOC_CLASSES.index(class_name)
                    self.samples.append({
                        'index': idx,
                        'image_id': image_id,
                        'label': class_idx
                    })

        self.indices = np.arange(0, len(self.samples))

        for x in self.samples:
            self.selected_sample_dict[x['image_id']] = 1

        self._update_video_list(select_all=True)

    def __len__(self):
        return len(self.selected_video_list)
    
    def _update_pseudo_labels(self, pseudo_label_dict):
        print("Updating the pseudo label dict")
        self.pseudo_labels = pseudo_label_dict.copy()

    def _update_video_list(self, select_all=True):
        '''
        Update the list of images based on the small-loss trick
        '''
        self.selected_video_list = []        
        for x in self.samples:
            if not select_all:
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
        voc_idx = sample['index']

        img, _ = self.voc[voc_idx]
        
        weak_img = self.weak_transform(img)
        strong_img = self.strong_transform(img)

        # Ensure strong_img has the correct shape for CleanAdapt scripts.
        # CleanAdapt usually expects things in B, C, T, H, W for 3D CNNs
        # BUT since we are doing 2D, we expect B, C, H, W.
        # The adapter_trainer expects: weak_seq, strong_seq, pseudo_target, orig_target, path = batch
        
        if self.pseudo_labels is not None:
            # We return strong_img here so that the code unpacks it cleanly.
            pseudo_label = self.pseudo_labels[image_id]
            return weak_img, strong_img, torch.from_numpy(np.array(pseudo_label)), \
                torch.from_numpy(np.array(video_label)), image_id
            
        # Note: CleanAdapt original dataset returned:
        # T.video_to_tensor(weak_seq), torch.from_numpy(...), video_name
        return weak_img, torch.from_numpy(np.array(video_label)), image_id
