import torch
import torch.nn as nn
import torch.nn.functional as F


class CLIPLoss(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.rank = args.rank
        self.world_size = args.world_size
        # cache state
        self.prev_num_logits = 0
        self.labels = {}

    def forward(self, text_features, image_features, logit_scale=2.659, additional_output=None):

        image_features = F.normalize(image_features, dim=-1)
        text_features = F.normalize(text_features, dim=-1)

        device = image_features.device
        logits_per_image = logit_scale * image_features @ text_features.T
        logits_per_text = logit_scale * text_features @ image_features.T

        # calculated ground-truth and cache if enabled
        num_logits = logits_per_image.shape[0]
        if self.prev_num_logits != num_logits or device not in self.labels:
            labels = torch.arange(num_logits, device=device, dtype=torch.long)
        else:
            labels = self.labels[device]

        total_loss = (
            F.cross_entropy(logits_per_image, labels) +
            F.cross_entropy(logits_per_text, labels)
            ) / 2 #* self.world_size
        

        return total_loss


class GNPELoss(nn.Module):
    def __init__(self, args) -> None:
        super(GNPELoss, self).__init__()
        self.soft_plus = nn.Softplus()

    def forward(self, logit_scale, text_features=None, image_features=None, scores=None,additional_output=None):
        if scores is None:
            image_features = F.normalize(image_features, dim=-1)
            text_features = F.normalize(text_features, dim=-1)

            scores = text_features @ image_features.T
        similarity_matrix = scores
        label_matrix = torch.eye(scores.shape[0], scores.shape[0], dtype=torch.bool, device=scores.device)

        positive_matrix = label_matrix
        negative_matrix = label_matrix.logical_not()

        similarity_matrix = similarity_matrix.view(-1)
        positive_matrix = positive_matrix.view(-1)
        negative_matrix = negative_matrix.view(-1)
        sp, sn = similarity_matrix[positive_matrix], similarity_matrix[negative_matrix]
        logit_p = - sp  * logit_scale
        logit_n = sn * logit_scale

        loss = self.soft_plus(torch.logsumexp(logit_n, dim=0) + torch.logsumexp(logit_p, dim=0))

        return loss
    

