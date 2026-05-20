import torch

def weighted_loss(y_pred, labels, species_weights, lambda2=1, bg_pred=None):
    """
    Full weighted loss function from Zbinden et al. 2024.
    Modified to not include random background points.

    :param y_pred: torch.Tensor, predicted values
    :param labels: torch.Tensor, true labels
    :param species_weights: torch.Tensor, weights for each species
    :param lambda2: float, weight for negative samples
    :param bg_pred: torch.Tensor, predicted background values (optional)
    :return: torch.Tensor, computed loss
    """
    if bg_pred is None: 
        lambda2 = 1
    batch_size = y_pred.size(0)
    loss_dl_pos = (log_loss(y_pred) * labels * species_weights.repeat((batch_size, 1))).mean()
    loss_dl_neg = (log_loss(1 - y_pred) * (1 - labels) * lambda2 * (species_weights/(species_weights - 1)).repeat((batch_size, 1))).mean() 
    if bg_pred is not None:
        loss_bg_neg = (log_loss(1 - bg_pred) * (1-lambda2)).mean()
        loss = loss_dl_pos + loss_dl_neg + loss_bg_neg
    else:
        loss = loss_dl_pos + loss_dl_neg
    return loss

def log_loss(pred):
    """
    Computes the log loss for the given predictions.
    
    :param pred: torch.Tensor, predicted values
    :return: torch.Tensor, computed log loss
    """
    return -torch.log(pred + 1e-5)