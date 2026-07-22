
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from PIL import Image
from torchvision.transforms import Compose, Normalize
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from utils.distributed import is_master


from torchvision.datasets.coco import CocoCaptions
import os
import random


class ItraDataset(Dataset):
    def __init__(self, datasets, args, index_mapping=None) -> None:
        super().__init__()
        self.datasets = datasets
        
        self.n_samples = []
        self.index2dataset = []
        self.n_classes = []

        for i in range(len(self.datasets)):
            dataset = self.datasets[i]
            self.n_samples.append(len(dataset))
            self.index2dataset.extend([i]*len(dataset))

            if dataset.type=='classification':
                self.n_classes.append(len(dataset.base_dataset.classes))
            elif dataset.type=='image-text-pairs':
                self.n_classes.append(len(dataset))

        if len(datasets) > 0:
            logging.info(f'Training data contains {len(datasets)} dataset(s): [{args.train_data}]. n-samples: {self.n_samples}, n-classes: {self.n_classes}')
        
        if index_mapping is None:
            self.index_mapping = torch.arange(sum(self.n_samples))
        else:
            self.index_mapping = index_mapping
        

    def __len__(self):
        return len(self.index_mapping)
    
    def __getitem__(self, episodic_index):
        
        index = self.index_mapping[episodic_index]
        dataset_index = self.index2dataset[index]
        
        previous_samples_sum = sum(self.n_samples[:dataset_index])         
        subset_index, image, caption, label, image_id, additionaldata, sg_texts, image_name = self.datasets[dataset_index][index-previous_samples_sum]

        if label!=-1:
            previous_classes_sum = sum(self.n_classes[:dataset_index])  
            label += previous_classes_sum

        return_data = (index, image, caption, label, image_id, )
        if additionaldata is not None:
            return_data += (additionaldata, )
        if sg_texts is not None:
            return_data += (sg_texts, )
        if image_name is not None:
            return_data += (image_name, )
        return return_data
        

class COCOCaptionsDataset(Dataset):
    def __init__(self, dataset_name, transforms, args):
        self.dataset_name = dataset_name

        if dataset_name=='mscoco_captions_2014':
            coco_train_root = os.path.join(args.datasets_dir, 'coco2014/train2014')
            coco_train_json = os.path.join(args.datasets_dir, 'coco2014/annotations/captions_train2014.json')
            self.coco_dataset = CocoCaptions(root=coco_train_root, annFile=coco_train_json, transform=transforms)
            
        elif dataset_name=='mscoco_captions':
            coco_train_root = os.path.join(args.datasets_dir, 'train2017')
            coco_train_json = os.path.join(args.datasets_dir, 'annotations/captions_train2017.json')
            self.coco_dataset = CocoCaptions(root=coco_train_root, annFile=coco_train_json, transform=transforms)

        elif dataset_name=='mscoco_captions_x0.1':
            coco_train_root = os.path.join(args.datasets_dir, 'coco2017/train2017')
            coco_train_json = os.path.join(args.datasets_dir, 'coco2017/annotations/captions_train2017.json')
            self.coco_dataset = CocoCaptions(root=coco_train_root, annFile=coco_train_json, transform=transforms)
        
        else:
            raise RuntimeError(f'{dataset_name} not supported!')
        
        self.type = 'image-text-pairs'
        
    def __len__(self):
        if self.dataset_name=='mscoco_captions_x0.1':
            return int(len(self.coco_dataset) * 0.1)
        else:
            return len(self.coco_dataset)

    def __getitem__(self, index):
        img, captions = self.coco_dataset[index]
        return index, img, captions[random.randint(0,4)], -1
  


class CsvDataset(Dataset):
    def __init__(self, input_filename, transforms, img_key, caption_key, aug=None, sep="\t", dataset_size=None, index_mapping=None, skip_image=False, images_dir='', args=None):
        logging.debug(f'Loading csv data from {input_filename}.')

        if 'rsicd' in input_filename:
            df = pd.read_csv(input_filename, sep=sep, encoding='gb18030')
        else:
            df = pd.read_csv(input_filename, sep=sep)
        
        self.images_dir = images_dir

        self.rs_dir = args.rs_dir
        self.use_rs = args.use_rs
        self.add_image_name = args.add_image_name
        


        self.images = df[img_key].tolist()
        self.captions = df[caption_key].tolist()

        self.transforms = transforms
        self.aug = aug
        self.inversed_normalize = Compose([
            Normalize((0.0, 0.0, 0.0), (1/0.26862954, 1/0.26130258, 1/0.27577711)),
            Normalize((-0.48145466, -0.4578275, -0.40821073), (1.0, 1.0, 1.0)),
            ])

        # Faster data loading. see https://github.com/pytorch/pytorch/issues/13246#issuecomment-905703662
        self.images = np.array(df[img_key].tolist()).astype(np.string_)
        self.captions = np.array(df[caption_key].tolist())
        
        for i in range(len(self.captions)):
            self.captions[i] = self.captions[i].encode('ascii',errors='ignore')

        self.captions = self.captions.astype(np.string_)



        self.image_ids = {}
        n = 0
        for image_name in df[img_key].tolist():
            if image_name not in self.image_ids.keys():
                self.image_ids[image_name] = n
                n += 1

        # use a subset of given dataset
        if dataset_size is not None:
            self.images = self.images[:dataset_size]
            self.captions = self.captions[:dataset_size]
        
        self.skip_image = skip_image
        self.type = 'image-text-pairs'
        logging.debug('Done loading data.')

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, index):
        texts = str(self.captions[index].decode('utf-8'))

        if self.skip_image:
            images = texts # skip image forward for efficient teacher caching 
        else:
            #images = self.transforms(Image.open(str(self.images[index])))
            
            image = Image.open(os.path.join(self.images_dir, str(self.images[index].decode('utf-8'))))
            
            image_train = self.transforms(image)
            if self.aug is not None:
                images = (image_train, self.aug(image))
            else:
                images = image_train
            image_id = self.image_ids[str(self.images[index].decode('utf-8'))]

            if self.use_rs:
                rs_feature = torch.load(os.path.join(self.rs_dir, str(self.images[index].decode('utf-8')+'.pt')))
            else:
                rs_feature = None


            sg_texts = None
            
            
            if self.add_image_name:
                image_name = str(self.images[index].decode('utf-8'))
            else:
                image_name = None
            
        
        return index, images, texts, -1, image_id, rs_feature, sg_texts, image_name

    def get_data(self, episode_index):
        idx = self.index_mapping[episode_index]
            
        # get image data
        
        pic = Image.open(str(self.images[idx].decode('utf-8')))
        
        
        image = self.inversed_normalize(self.transforms(pic))
        texts = self.captions[idx].decode('utf-8')
        
        return image, texts


@dataclass
class DataInfo:
    dataset: Dataset
    dataloader: DataLoader
    sampler: DistributedSampler


def get_data(args, preprocess_fns):
    preprocess_fn, _, preprocess_aug = preprocess_fns
    is_train = True
    
    data = {}
    if args.train_data is not None:
        datasets = []
        for dataset_name in args.train_data.split(','):
            if 'mscoco_captions' in dataset_name:
                dataset = COCOCaptionsDataset(dataset_name=dataset_name, transforms=preprocess_fn, args=args)
            else:
                dataset = CsvDataset(
                    dataset_name,
                    preprocess_fn,
                    aug=None,
                    img_key=args.csv_img_key,
                    caption_key=args.csv_caption_key,
                    sep=args.csv_separator,
                    dataset_size=args.dataset_size,
                    #skip_image=args.cache_teacher is not None
                    images_dir=args.images_dir,
                    args=args
                    )
            datasets.append(dataset)

        dataset = ItraDataset(datasets, args)

        num_samples = len(dataset)
        sampler = DistributedSampler(dataset) if args.distributed and is_train else None
        shuffle = is_train and sampler is None

        dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.workers,
            pin_memory=False,
            sampler=sampler,
            drop_last=False,
            persistent_workers=args.workers>0
        )
        dataloader.num_samples = num_samples
        dataloader.num_batches = len(dataloader)

        data["train"] = DataInfo(dataset, dataloader, sampler)

        if is_master(args):
            logging.info(f'Dataset initialized:')
            logging.info(f'\tdataset n_sample: \t{len(data["train"].dataset)}')
            logging.info(f'\tdataloader n_step: \t{len(data["train"].dataloader)}')

    return data


