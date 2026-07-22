import logging
import os
import json
from utils.distributed import is_master
from .retrieval import retrieval_evaluation

try:
    import wandb
except ImportError:
    wandb = None

def evaluate(model, epoch, preprocess, args, tb_writer=None):
    if args.distributed and not is_master(args):
        return
    logging.info( f"Starting evaluation of [{args.name}] at epoch {epoch}")

    args.evaluation_workers = 8

    model.eval()
    all_metrics = {}
        
    # Image-text retrieval
    metrics = {}
    retrieval_metrics = retrieval_evaluation(model, epoch, preprocess, args)
    metrics.update(retrieval_metrics)
    all_metrics.update(retrieval_metrics)
    for name, val in metrics.items():
        if tb_writer is not None:
            tb_writer.add_scalar(f"eval_retrieval/{name}", val, epoch)
        if args.wandb:
            wandb.log({f"eval_retrieval/{name}": val, 'epoch': epoch})


    logging.info( f"Finished evaluation of [{args.name}] at epoch {epoch}\n" + "\n".join([f"\t{k}\t{v}" for k, v in all_metrics.items()]))

                
    if args.save_logs:
        with open(os.path.join(args.logs, args.name, "results.jsonl"), "a+") as f:
            f.write(json.dumps(all_metrics))
            f.write("\n")

        
    return all_metrics
