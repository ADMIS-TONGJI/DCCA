import logging
import math
import time
from contextlib import suppress

import torch
import torch.nn as nn

try:
    import wandb
except ImportError:
    wandb = None

from utils.training_utils import AverageMeter
from utils.distributed import is_master, gather_features, get_gathered_item
from loss import NEED_GATHER
import torch.distributed.nn
# from loss import CLIPLoss

def train_one_epoch(
    model, 
    data, 
    epoch, 
    optimizer, 
    scaler, 
    scheduler,  
    loss, 
    args, 
    writer 
    ):
    device = torch.device(args.device) 
    autocast = torch.cuda.amp.autocast if args.precision == 'amp' else suppress

    model.train()  
    model_without_ddp = model.module if args.distributed else model
    
    if args.lock_text_model:
        model_without_ddp.text_backbone.eval()
        if is_master(args):
            logging.info('set text backbone to .eval() mode')
    if args.lock_image_model:
        model_without_ddp.image_backbone.eval()
        if is_master(args):
            logging.info('set image backbone to .eval() mode')

    dataloader, sampler = data['train'].dataloader, data['train'].sampler
    if args.distributed and sampler is not None:
        sampler.set_epoch(epoch)
    num_batches_per_epoch = dataloader.num_batches

    batch_time_m = AverageMeter()
    data_time_m = AverageMeter()
    end = time.time()
    

    for i, batch in enumerate(dataloader):
        step = num_batches_per_epoch * epoch + i
        scheduler(step)

        index, images, texts, labels, image_indices = batch[:5]
        rs_features = batch[5] if args.use_rs and len(batch) > 5 else None
        
        # all_labels = get_gathered_item(labels.cuda(), args)
        # all_index = get_gathered_item(index.cuda(), args)
        
        if len(index)!=args.batch_size:
            continue  # drop the last incomplete batch if train        


        images = images.to(device=device, non_blocking=True)
        if args.use_rs:
            rs_features = rs_features.to(device=device, non_blocking=True)

        data_time_m.update(time.time() - end)
        
        optimizer.zero_grad()

        # # # # # # # # # # # # # # # # # # 
        # model forward
        # # # # # # # # # # # # # # # # # # 
        with autocast():
            image_features, text_features, logit_scale, additional_output = model(images, texts, text_only=False, image_indices=image_indices, rs_features=rs_features)

            # gather features
            if args.distributed and args.loss in NEED_GATHER:
                all_image_features, all_text_features = gather_features(
                    image_features, text_features,
                    args.local_loss, args.gather_with_grad, 
                    args.rank, args.world_size
                    )

                # all_image_features = torch.distributed.nn.all_gather(image_features)
                # all_image_features = torch.cat(all_image_features, dim=0)
                # all_text_features = torch.distributed.nn.all_gather(text_features)
                # all_text_features = torch.cat(all_text_features, dim=0)

                
            else:
                all_image_features = image_features
                all_text_features = text_features


            align_loss = loss(
                text_features=all_text_features, 
                image_features=all_image_features, 
                logit_scale=logit_scale, 
                additional_output=additional_output
            )
                
            total_loss = align_loss

            if args.use_rs:
                total_loss += additional_output.mse_loss_rs * args.rs_co

            if args.use_klall:
                total_loss += additional_output.kl_loss * args.klall_co



        # # # # # # # # # # # # # # # # # # 
        # loss backward
        # # # # # # # # # # # # # # # # # # 
        if scaler is not None:
            scaler.scale(total_loss).backward()
            scaler.unscale_(optimizer)
            norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
            
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.max_grad_norm)
            optimizer.step()

        batch_time_m.update(time.time() - end)
        end = time.time()
        batch_count = i + 1
        if is_master(args) and (i % 10 == 0 or batch_count == num_batches_per_epoch):
            batch_size = len(images)
            num_samples = batch_count * batch_size * args.world_size
            samples_per_epoch = dataloader.num_samples
            percent_complete = 100.0 * batch_count / num_batches_per_epoch
            sample_digits = math.ceil(math.log(dataloader.num_samples + 1, 10))

            # NOTE loss is coarsely sampled, just master node and per log update
            logging.info(
                f"Train Epoch: {epoch+1}/{args.epochs} [{num_samples:>{sample_digits}}/{samples_per_epoch} ({percent_complete:.0f}%)] "
                f"Loss: {total_loss.item():.5f} "
                f"Data (t): {data_time_m.avg:.3f} "
                f"Batch (t): {batch_time_m.avg:.3f} "
                f"LR: {optimizer.param_groups[0]['lr']:3f} "
                f"grad: {norm:1f} "
            )
            
            # Save train loss / etc. Using non avg meter values as loggers have their own smoothing
            log_data = {
                "loss-align": align_loss.item(),
                "learning_rate": optimizer.param_groups[0]["lr"],
                "gradient-norm": norm,
                "logit_scale": model.module.logit_scale.item() if args.distributed else model.logit_scale.item(),
                "total_loss": total_loss.item(),
            }
            profiling = {
                "batch data time (s)": data_time_m.val,
                "bathc total time (s)": batch_time_m.val,
            }
                
            for name, val in log_data.items():
                name = "training/" + name
                if writer is not None:
                    writer.add_scalar(name, val, step)
                if args.wandb:
                    assert wandb is not None, 'Please install wandb.'
                    wandb.log({name: val, 'step': step})

            for name, val in profiling.items():
                name = "profiling/" + name
                if writer is not None:
                    writer.add_scalar(name, val, step)
                if args.wandb:
                    assert wandb is not None, 'Please install wandb.'
                    wandb.log({name: val, 'step': step})

            # resetting batch / data time meters per log window
            batch_time_m.reset()
            data_time_m.reset()

    




