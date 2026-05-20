import argparse
import torch
import numpy as np
from tqdm import tqdm
from torcheval.metrics.functional import binary_auroc

from utils import multimodal_model_setup

if __name__ == "__main__": 
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--run_name", required=True, help="Run name")
    parser.add_argument("-d", "--modeldir", default="models/", help="Model directory")
    parser.add_argument("-e", "--epoch", choices=["best", "last"], default="best")
    
    args = parser.parse_args()
    run_name = args.run_name
    modeldir = args.modeldir
    epoch = args.epoch

    print("model setup")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, test_loader, _, model, species, optim_name, optimizer, loss_fn, species_weights, val_loss_fn, n_epochs = multimodal_model_setup(run_name, modeldir, dev, train=False, val=False, test=True)
    
    if epoch == "best": 
        model_path = f"{modeldir}{run_name}/best_val_auc.pth"
    elif epoch == "last":
        model_path = f"{modeldir}{run_name}/last.pth"
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    model.eval()
    if optim_name == "SGDScheduleFee": optimizer.eval()
    with torch.no_grad():
        labels_list, y_pred_list = [], []
        for inputs, labels in tqdm(test_loader):
            inputs = [i.to(torch.float32).to(dev) for i in inputs]
            labels_list.append(labels)
            labels = labels.to(torch.float32).to(dev) 

            logits, _ = model(inputs)
            y_pred = torch.sigmoid(logits)
            y_pred_list.append(y_pred.cpu().detach())
        
        print('compute test AUC')
        labels = torch.cat(labels_list).T
        y_pred = torch.cat(y_pred_list).T
        chunk_size = 500
        auc_list = []
        for i in range(int(labels.shape[0]/chunk_size)+1):
            auc_list.append(binary_auroc(y_pred[i*chunk_size:(i+1)*chunk_size,:].to(dev), labels[i*chunk_size:(i+1)*chunk_size,:].to(dev), num_tasks=labels[i*chunk_size:(i+1)*chunk_size,:].shape[0]))
        auc_list = torch.cat(auc_list).cpu().detach().numpy()
        auc = np.median(auc_list)
            
        print(f"\TEST MEDIAN AUC={auc}")
        np.save(f"{modeldir}/{run_name}/test_auc_list_{epoch}.npy", auc_list)
