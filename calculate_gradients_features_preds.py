import argparse
import torch
import numpy as np
import pandas as pd
import os
from tqdm import tqdm

from utils import multimodal_model_setup

if __name__ == "__main__": 
    parser = argparse.ArgumentParser()
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--run_name", required=True, help="Run name")
    parser.add_argument("-d", "--modeldir", default="models/", help="Model directory")
    parser.add_argument("-p", "--path_to_data")
    parser.add_argument("-e", "--epoch", choices=["best", "last"], default="best")
    parser.add_argument("-l", "--len_vectors", default=64)
    parser.add_argument("-n", "--n_modalities_scales", default=6)
    
    args = parser.parse_args()
    run_name = args.run_name
    modeldir = args.modeldir
    path_to_data = args.path_to_data
    epoch = args.epoch
    len_vectors = args.len_vectors
    n_modalities_scales = args.n_modalities_scales

    print("model setup")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert os.path.exists(path_to_data)
    _, _, _, data_loader, model, species, optim_name, optimizer, loss_fn, species_weights, val_loss_fn, n_epochs = multimodal_model_setup(run_name, modeldir, dev, train=False, val=False, test=False, other_data=path_to_data)

    if epoch == "best": 
        model_path = f"{modeldir}{run_name}/best_val_auc.pth"
    elif epoch == "last":
        model_path = f"{modeldir}{run_name}/last.pth"
    
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    model.eval()
    if optim_name == "SGDScheduleFee": optimizer.eval()
    feature_list = []
    gradients_list = []
    pred_list = []
    for inputs, labels in tqdm(data_loader):
        inputs = [i.to(torch.float32).to(dev) for i in inputs]
        model.zero_grad()
        logits, features = model(inputs)
        feature_list.append(features.cpu().detach().numpy())
        features.retain_grad()
        pred = torch.sigmoid(logits)
        pred_list.append(pred.cpu().detach().numpy())

        sample_gradients = []
        for idx in range(pred.shape[1]):
            model.zero_grad()
            pred[:,idx].sum().backward(retain_graph=True)
            gradients = features.grad
            sample_gradients.append(gradients)        
        gradients_list.append(torch.stack(sample_gradients).cpu().detach().numpy())
        
    features_stacked = np.vstack(feature_list)
    print("saving features")
    np.save(f"{modeldir}/{run_name}/features_{epoch}_epoch.npy", features_stacked)

    pred_stacked = np.vstack(pred_list)
    print("saving pred")
    np.save(f"{modeldir}/{run_name}/pred_{epoch}_epoch.npy", pred_stacked)

    gradients_list_cpu = [g.cpu().detach().numpy() for g in gradients_list]
    gradients_concat = np.concatenate(gradients_list, axis=1)
    print("saving gradients")
    np.save(f"{modeldir}/{run_name}/gradients_{epoch}_epoch.npy", gradients_concat)

    abs_gradients = np.abs(gradients)
    abs_grad_times_feat = abs_gradients * features 
    np.save(f"{modeldir}/{run_name}/abs_grad_times_feat_{epoch}_epoch.npy", abs_grad_times_feat)
    agg_grad_times_feat = np.stack([abs_grad_times_feat[:,:,i*len_vectors:(i+1)*len_vectors].sum(axis=2) for i in range(n_modalities_scales)]) 
    agg_grad_times_feat = agg_grad_times_feat / agg_grad_times_feat.sum(axis=0)
    np.save(f"{modeldir}/{run_name}/agg_grad_times_feat_{epoch}_epoch.npy", agg_grad_times_feat)

