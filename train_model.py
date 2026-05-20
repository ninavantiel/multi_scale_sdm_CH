import argparse
import os
import numpy as np
import torch
import csv
import time
from tqdm import tqdm
from torcheval.metrics.functional import binary_auroc
import gc
from utils import multimodal_model_setup, seed_everything

if __name__ == "__main__": 
    seed_everything(42)
    parser = argparse.ArgumentParser()
    parser.add_argument("-r", "--run_name", required=True, help="Run name")
    parser.add_argument("-d", "--modeldir", default="models/", help="Model directory")

    args = parser.parse_args()
    run_name = args.run_name
    modeldir = args.modeldir
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"*** MODEL SETUP {run_name} ***")
    train_loader, val_loader, _, _, model, species, optim_name, optimizer, loss_fn, species_weights, val_loss_fn, n_epochs = multimodal_model_setup(run_name, modeldir, dev)
    np.save(f"{modeldir}/{run_name}/species.npy", species)
    
    print(f"*** MODEL TRAINING {run_name} ***")
    if os.path.exists(f"{modeldir}{run_name}/last.pth"): 
        print(f"\nLoading model from checkpoint")
        checkpoint = torch.load(f"{modeldir}{run_name}/last.pth")
        start_epoch = checkpoint['epoch'] + 1
        model.load_state_dict(checkpoint['state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        max_val_auc = torch.load(f"{modeldir}{run_name}/best_val_auc.pth")['val_auc']
    else:
        start_epoch = 0
        max_val_auc = 0
        with open(f"{modeldir}/{run_name}/logs.csv", 'w') as f:
            csv.writer(f).writerow(['epoch','train_loss','val_loss','val_auc', 'time'])
    
    for epoch in range(start_epoch, n_epochs):
        print(f"EPOCH {epoch}")
        tic = time.time()

        model.train()
        if optim_name == "SGDScheduleFee": optimizer.train()
        train_loss_list = []
        for inputs, labels in tqdm(train_loader):
            inputs = [i.to(torch.float32).to(dev) for i in inputs]
            labels = labels.to(torch.float32).to(dev)

            logits, _ = model(inputs)
            y_pred  = torch.sigmoid(logits)
            train_loss = loss_fn(y_pred, labels, species_weights)
            train_loss_list.append(train_loss.cpu().detach())

            optimizer.zero_grad()
            train_loss.backward()
            optimizer.step()
        
        avg_train_loss = np.mean(train_loss_list)
        print(f"{epoch}) TRAIN LOSS={avg_train_loss}")

        model.eval()
        if optim_name == "SGDScheduleFee": optimizer.eval()
        with torch.no_grad():
            val_loss_list, labels_list, y_pred_list = [], [], []
            for inputs, labels in tqdm(val_loader):
                inputs = [i.to(torch.float32).to(dev) for i in inputs]
                labels_list.append(labels.cpu())
                labels = labels.to(torch.float32).to(dev) 

                logits, _ = model(inputs)
                y_pred = torch.sigmoid(logits)
                y_pred_list.append(y_pred.cpu())

                val_loss = val_loss_fn(y_pred, labels).cpu()
                val_loss_list.append(val_loss)

                # auc = binary_auroc(y_pred.T, labels.T, num_tasks=labels.shape[1])
                # val_auc_list.append(auc.cpu())
                
            avg_val_loss = np.mean(val_loss_list)
            print('compute val AUC')
            # auc_list = torch.stack(val_auc_list).mean(axis=0)
            # auc = auc_list.median().item()
            
            labels = torch.cat(labels_list).T
            y_pred = torch.cat(y_pred_list).T
            chunk_size = 500
            auc_list = []
            for i in range(int(labels.shape[0]/chunk_size)+1):
                auc_list.append(binary_auroc(y_pred[i*chunk_size:(i+1)*chunk_size,:].to(dev), labels[i*chunk_size:(i+1)*chunk_size,:].to(dev), num_tasks=labels[i*chunk_size:(i+1)*chunk_size,:].shape[0]))
            auc_list = torch.cat(auc_list).cpu().detach().numpy()
            auc = np.median(auc_list)

            del labels_list, y_pred_list
            torch.cuda.empty_cache()
            gc.collect()
            print(f"\tVALIDATION LOSS={avg_val_loss} \nVALIDATION MEDIAN AUC={auc}")
            
        toc = time.time()

        with open(f"{modeldir}/{run_name}/logs.csv", 'a') as f:
            csv.writer(f).writerow([epoch, avg_train_loss, avg_val_loss, auc, toc-tic])

        # model checkpoint
        torch.save({
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'train_loss': avg_train_loss,
            'val_loss': avg_val_loss,
            'val_auc': auc
        }, f"{modeldir}/{run_name}/last.pth") 
        np.save(f"{modeldir}/{run_name}/auc_list_last.npy", auc_list)

        # save best model
        if auc > max_val_auc:
            print("Best iteration yet! Saving model...")
            max_val_auc = auc
            torch.save({
                'epoch': epoch,
                'state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'val_auc': auc
            }, f"{modeldir}{run_name}/best_val_auc.pth")
            np.save(f"{modeldir}/{run_name}/auc_list_best_val_auc.npy", auc_list)

        print(f"Epoch {epoch}: Max GPU mem {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
        torch.cuda.reset_peak_memory_stats()
