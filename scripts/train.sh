card=$1


logs=/path/to/logs
epochs=7 
batch_size=100
lr=1e-5
weight_decay=0.5
max_grad_norm=50.0
warmup=100
seed=0
# 获取日期
date=$(date "+%Y-%m-%d-%H-%M-%S")


name=$date'__ep'$epochs-b$batch_size'-lr'$lr'-wd'$weight_decay'-w'$warmup'-g'$max_grad_norm'-s'$seed

cd /path/to/root/directory

args=(
    --train-data /path/to/train/data
    --images-dir /path/to/train/images
    --csv-separator , 
    --csv-img-key filename 
    --csv-caption-key title 
    --retrieval-data /path/to/val/data
    --retrieval-images-dir /path/to/val/images 
    --retrieval-csv-separator , 
    --retrieval-csv-img-key filename 
    --retrieval-csv-caption-key title 
    --retrieval-frequency 1
    --epochs $epochs
    --save-frequency 0 
    --batch-size $batch_size
    --workers 2
    --lr $lr
    --warmup $warmup
    --weight_decay $weight_decay
    --max-grad-norm $max_grad_norm
    --image-text-model ViT-B-16 
    --model-builder openclip 
    --pretrained-model 
    --report-to tensorboard 
    --logs $logs
    --name $name
    --cache-dir /path/to/cache/dir
    --seed $seed
    --loss GNPELoss 
    --use-klall
    --klall-co 5
    --kl2-co 1
    --kl34-co 0.5
    --use-rs
    --rs-dir /path/to/rs/dir
    --rs-co 1 
)


echo "Single GPU training"
CUDA_VISIBLE_DEVICES=$card python -m main "${args[@]}"
