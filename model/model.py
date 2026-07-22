import logging
import os
import open_clip.transformer
import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

import open_clip

from utils.distributed import is_master
from utils.training_utils import debug_print, debug_exit, debug_draw_attention_mask
from loss import NEED_LOGIT_SCALE
from contextlib import suppress




AVALIABLE_MODEL_BUILDER = ['openclip', 'chineseclip', 'huggingface', 'sbert']


def get_model(args):
    logging.info(f'Builing model for rank {args.rank}')
    
    if is_master(args):
        logging.info(f'Loading [{args.image_text_model}] as clip model via [{args.model_builder}]. Pretrained={args.pretrained_model}')

    if args.model_builder=='openclip':
        CLIP_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            model_name=args.image_text_model,
            pretrained=args.model_tag if args.pretrained_model else '',
            precision=args.precision,
            device=args.device,
            jit=args.torchscript,
            force_quick_gelu=args.force_quick_gelu,
            cache_dir=os.path.join(args.cache_dir, 'open_clip')
        )
        if args.load_clip_weights:
            checkpoint = torch.load(args.load_clip_weights_from, map_location="cpu")
            msg = CLIP_model.load_state_dict(checkpoint)
            logging.info(f"load_state_dict: {msg}")

        image_backbone = CLIP_model.visual
        CLIP_model.visual = None
        text_backbone = CLIP_model
        
        tokenizer = open_clip.tokenize
        args.text_width, args.text_dim = text_backbone.text_projection.size()
        text_backbone.layers = open_clip.get_model_config(args.image_text_model)['text_cfg']['layers']

        
        
        args.image_dim = image_backbone.output_dim
        image_backbone.layers = open_clip.get_model_config(args.image_text_model)['vision_cfg']['layers']
        if type(image_backbone.layers) == list:
            image_backbone.layers = len(image_backbone.layers)
        if 'RN' in args.image_text_model:
            image_backbone.arch = 'ResNet'
            image_backbone.layers += 2 # stem and attention pooling accont for two layers
        elif 'ViT' in args.image_text_model:
            image_backbone.arch = 'ViT'
        else:
            raise RuntimeError(f'Unrecognized image backbone architechture')

    elif args.model_builder=='huggingface':

        CLIP_model, preprocess_train, preprocess_val = open_clip.create_model_and_transforms(
            model_name=args.image_text_model,
            pretrained=args.model_tag,
            precision=args.precision,
            device=args.device,
            jit=args.torchscript,
            force_quick_gelu=args.force_quick_gelu,
            # cache_dir=os.path.join(args.cache_dir, 'open_clip')
        )
        if args.load_clip_weights:
            checkpoint = torch.load(args.load_clip_weights_from, map_location="cpu")
            msg = CLIP_model.load_state_dict(checkpoint)
            logging.info(f"load_state_dict: {msg}")

        image_backbone = CLIP_model.visual
        CLIP_model.visual = None
        text_backbone = CLIP_model
        
        tokenizer = open_clip.tokenize
        args.text_width, args.text_dim = text_backbone.text_projection.size()
        text_backbone.layers = open_clip.get_model_config(args.image_text_model)['text_cfg']['layers']

        
        
        args.image_dim = image_backbone.output_dim
        image_backbone.layers = open_clip.get_model_config(args.image_text_model)['vision_cfg']['layers']
        if type(image_backbone.layers) == list:
            image_backbone.layers = len(image_backbone.layers)
        if 'RN' in args.image_text_model:
            image_backbone.arch = 'ResNet'
            image_backbone.layers += 2 # stem and attention pooling accont for two layers
        elif 'ViT' in args.image_text_model:
            image_backbone.arch = 'ViT'
        else:
            raise RuntimeError(f'Unrecognized image backbone architechture')

            
    else:
        raise RuntimeError(f'model builder "{args.model_builder}" is not supported.')
    
   
    # Set 'param.required_grad' to implement partial finetune
    for name, param in text_backbone.named_parameters():
        param.requires_grad = False if args.lock_text_model else True
        if args.lock_text_partial != '':
            for keyword in args.lock_text_partial.split(','):
                if keyword.replace('!', '') in name:
                    if '!' in keyword:
                        param.requires_grad = True
                        if args.lock_text_model:
                            break
                    else:
                        param.requires_grad = False
                        if not args.lock_text_model:
                            break
                    
    for name, param in image_backbone.named_parameters():
        param.requires_grad = False if args.lock_image_model else True
        if args.lock_image_partial != '':
            for keyword in args.lock_image_partial.split(','):
                if keyword.replace('!', '') in name:
                    if '!' in keyword:
                        param.requires_grad = True
                        if args.lock_image_model:
                            break
                    else:
                        param.requires_grad = False
                        if not args.lock_image_model:
                            break
    
   
    if args.use_klall and args.use_rs:
        model = ItraModelKLAllRS(
            text_backbone=text_backbone, 
            image_backbone=image_backbone, 
            tokenizer=tokenizer, 
            args=args
        )
    else:
        model = ItraModel(
            text_backbone=text_backbone, 
            image_backbone=image_backbone, 
            tokenizer=tokenizer, 
            args=args
            )
        
    return model, preprocess_train, preprocess_val, preprocess_val



class ItraModel(nn.Module):
    def __init__(self, text_backbone, image_backbone, tokenizer, args) -> None:
        super().__init__()
        self.device = args.device
        self.text_model = args.image_text_model
        self.args = args
    
    # text backbone
        self.text_backbone = text_backbone
        self.text_pooler = args.text_pooler
        if self.text_pooler!= 'cls':
            self.text_backbone.pooler = nn.Identity()
        self.text_dim = args.text_dim
        self.text_width = args.text_dim
        self.tokenizer = tokenizer        
        self.model_builder = args.model_builder
        self.max_seq_length = args.max_seq_length
            
        self.image_context = torch.no_grad if (
            args.lock_image_model and 
            '!' not in args.lock_image_partial
            ) else suppress 
            
        self.text_context = torch.no_grad if (
            args.lock_text_model and 
            '!' not in args.lock_text_partial
            ) else suppress
        
        if is_master(args):
            logging.info(f'Calculate gradients for image backbone?\t{self.image_context==suppress}')
            logging.info(f'Calculate gradients for text backbone?\t{self.text_context==suppress}')
        

    # image backbone
        self.image_backbone = image_backbone
        self.image_dim = image_backbone.output_dim

        if args.loss in NEED_LOGIT_SCALE:
            if hasattr(self.text_backbone, 'logit_scale'):
                self.logit_scale = self.text_backbone.logit_scale 
                self.text_backbone.logit_scale = None
            else:
                self.logit_scale = torch.autograd.Variable(torch.ones(1) * np.log(1 / args.logit_scale)).to(self.device)
            self.logit_scale = nn.Parameter(self.logit_scale)
            self.logit_scale.requires_grad = True
        else:
            self.logit_scale = torch.zeros(1)

        self.to(self.device)

    def reinit_logit_scale(self, logit_scale):
        self.logit_scale = torch.nn.parameter.Parameter(torch.ones(1) * np.log(1 / logit_scale))#.to(self.device)
        #self.logit_scale.to(self.device)
        self.to(self.device)
    

    def build_cls_mask(self, text, cast_dtype: torch.dtype):
        cls_mask = (text != 0).unsqueeze(1)
        cls_mask = torch.nn.functional.pad(cls_mask, (0, 1, cls_mask.shape[2], 0), value=True)
        additive_mask = torch.empty(cls_mask.shape, dtype=cast_dtype, device=cls_mask.device)
        additive_mask.fill_(0)
        additive_mask.masked_fill_(~cls_mask, float("-inf"))
        additive_mask = torch.repeat_interleave(additive_mask, self.heads, 0)
        return additive_mask



    def encode_image(self, images, projection=False):
        with self.image_context():

            image_features = self.image_backbone(images)
            image_tokens = None

        return image_features.float(), image_tokens # 


    def encode_text(self, texts, projection=False):
        with self.text_context():
            context_length = 77
            texts = self.tokenizer(texts, context_length=context_length).to(self.device)
            def open_clip_forward(texts):
                x = self.text_backbone.token_embedding(texts)  # [batch_size, n_ctx, d_model] (bs, 77, 512)
                x = x + self.text_backbone.positional_embedding
                x = x.permute(1, 0, 2)  # NLD -> LND
                x = self.text_backbone.transformer(x, attn_mask=self.text_backbone.attn_mask)
                x = x.permute(1, 0, 2)  # LND -> NLD
                x = self.text_backbone.ln_final(x) # [batch_size, n_ctx, transformer.width]
                # take features from the eot embedding (eot_token is the highest number in each sequence)
                x = x[torch.arange(x.shape[0]), texts.argmax(dim=-1)] @ self.text_backbone.text_projection
                return x
            text_features = open_clip_forward(texts)

        return text_features


    def forward(self, images, texts, text_only, image_indices=None, rs_features=None):
        """
        images: torch.tensor (batchs_size, preprocessed image)
        texts:  torch.tensor (batchs_size, token_indexs)
        """
        text_features = self.encode_text(texts, projection=True)

        image_features, _ = self.encode_image(images, projection=True)
        
        return image_features, text_features, self.logit_scale.exp(), AdditionalOutput()

def _expand_token(token, batch_size: int):
    return token.view(1, 1, -1).expand(batch_size, -1, -1)

class AdditionalOutput:
    def __init__(self, 
                 itm_output=None, 
                 aug_image_features=None, 
                 aug_text_features=None,
                 scores=None,
                 logit_scale_dy=None,
                 mse_loss_rs=None,
                 mse_loss_sg=None,
                 cls_text_features_sg=None,
                 cls_masks=None,
                 kl_loss=None,
                 ):
        self.itm_output = itm_output
        self.aug_image_features = aug_image_features
        self.aug_text_features = aug_text_features
        self.scores=scores
        self.logit_scale_dy=logit_scale_dy
        self.mse_loss_rs = mse_loss_rs
        self.mse_loss_sg = mse_loss_sg
        self.cls_text_features_sg=cls_text_features_sg
        self.cls_masks=cls_masks
        self.kl_loss=kl_loss



def kl_loss(features, embedding, tem):
    features = F.normalize(features, dim=-1)
    embedding = F.normalize(embedding, dim=-1)

    cosine_distance_l = 0.5 * (1 + torch.mm(features, features.t())) 
    cosine_distance_h = 0.5 * (1 + torch.mm(embedding, embedding.t()))
    W_h0 = torch.softmax(cosine_distance_h / tem, dim=0).t()
    W_l0 = torch.softmax(cosine_distance_l / tem, dim=0).t()

    cross_loss0 = F.kl_div(W_l0.log(), W_h0, reduction='sum')

    knowledge_loss = cross_loss0.mean()
    return knowledge_loss


def kl_loss2(features, embedding, tem):
    features = F.normalize(features, dim=-1)
    embedding = F.normalize(embedding, dim=-1)

    cosine_distance_l = 0.5 * (1 + torch.mm(features, features.t())) 
    cosine_distance_h = 0.5 * (1 + torch.mm(embedding, embedding.t()))
    W_h0 = torch.softmax(cosine_distance_h / tem, dim=0).t()
    W_l0 = torch.softmax(cosine_distance_l / tem, dim=0).t()

    cross_loss0 = F.kl_div(W_h0.log(), W_l0, reduction='sum')

    knowledge_loss = cross_loss0.mean()
    return knowledge_loss

def kl_loss3(features, embedding, tem):
    features = F.normalize(features, dim=-1)
    embedding = F.normalize(embedding, dim=-1)

    cosine_distance_l = 0.5 * (1 + torch.mm(features, embedding.t())) 
    cosine_distance_h = 0.5 * (1 + torch.mm(embedding, features.t()))
    W_h0 = torch.softmax(cosine_distance_h / tem, dim=0).t()
    W_l0 = torch.softmax(cosine_distance_l / tem, dim=0).t()

    cross_loss0 = F.kl_div(W_h0.log(), W_l0, reduction='sum')

    knowledge_loss = cross_loss0.mean()
    return knowledge_loss

def kl_loss4(features, embedding, tem):
    features = F.normalize(features, dim=-1)
    embedding = F.normalize(embedding, dim=-1)

    cosine_distance_l = 0.5 * (1 + torch.mm(features, embedding.t())) 
    cosine_distance_h = 0.5 * (1 + torch.mm(embedding, features.t()))
    W_h0 = torch.softmax(cosine_distance_h / tem, dim=0).t()
    W_l0 = torch.softmax(cosine_distance_l / tem, dim=0).t()

    cross_loss0 = F.kl_div(W_l0.log(), W_h0, reduction='sum')

    knowledge_loss = cross_loss0.mean()
    return knowledge_loss


    

class ItraModelKLAllRS(ItraModel):
    def __init__(self, text_backbone, image_backbone, tokenizer, args) -> None:
        super().__init__(text_backbone, image_backbone, tokenizer, args)
        self.upsample = nn.Linear(512, 2048)
        
        self.mse_loss = nn.MSELoss()
        self.args = args
    
        self.to(self.device)

    def forward(self, images, texts, text_only, image_indices=None, rs_features=None):
        """
        images: torch.tensor (batchs_size, preprocessed image)
        texts:  torch.tensor (batchs_size, token_indexs)
        """
        text_features = self.encode_text(texts, projection=True)

        image_features, _ = self.encode_image(images, projection=True)


        # up_image_features = self.upsample(image_features)

        # mse_loss = self.mse_loss(up_image_features, rs_features)
        if self.args.klall_type == 'kl':
            kl34_loss = kl_loss3(image_features, text_features, tem=1) + kl_loss4(image_features, text_features, tem=1)
        else:
            raise NotImplementedError('klall_type not implemented')
        KL_loss = kl_loss(image_features, text_features, tem=1) + kl_loss2(image_features, text_features, tem=1) * self.args.kl2_co + kl34_loss * self.args.kl34_co


        up_image_features = self.upsample(image_features)

        mse_loss = self.mse_loss(up_image_features, rs_features)
        
        return image_features, text_features, self.logit_scale.exp(), AdditionalOutput(
            kl_loss=KL_loss,
            mse_loss_rs=mse_loss
            )

