import pandas as pd
from pathlib import Path
from yolov5.classify import train, val
import os
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

def get_train_val_metrics(csv_file):
    """Extracts Training Loss, Val Loss, and Val Acc from the training log."""
    df = pd.read_csv(csv_file)
    latest = df.iloc[-1]
    t_loss = latest[[c for c in df.columns if 'train/loss' in c][0]]
    v_loss = latest[[c for c in df.columns if 'val/loss' in c][0]] 
    v_acc  = latest[[c for c in df.columns if 'accuracy_top1' in c][0]]
    return t_loss, v_loss, v_acc

def swap_and_evaluate(target_split_name, data_path, project_path, name):
    """Swaps folders and returns (loss, top1_acc) directly from the API return value."""
    val_dir = data_path / 'val'
    target_dir = data_path / target_split_name
    temp_dir = data_path / 'val_original_backup'
    
    if val_dir.exists(): val_dir.rename(temp_dir)
    target_dir.rename(val_dir)
    criterion = nn.CrossEntropyLoss()
    try:
        # YOLOv5 classify/val.py returns (top1, top5, loss)
        results = val.run(
            weights=str(project_path / name / 'weights' / 'last.pt'),
            data=str(data_path),
            imgsz=224,
            project=str(project_path),
            name='eval_temp',
            exist_ok=True,
            device='', # uses default (CUDA if available)
            criterion=criterion
        )
        
        if isinstance(results, (list, tuple)):
            split_acc = results[0]
            split_loss = results[2]
        else:
            split_acc = getattr(results, 'top1', 0.0)
            split_loss = getattr(results, 'loss', 0.0)
            
    finally:
        val_dir.rename(target_dir)
        if temp_dir.exists(): temp_dir.rename(val_dir)
            
    return split_loss, split_acc


def plot_final_metrics(csv_path, run_name):
    history = pd.read_csv(csv_path).to_dict(orient='list')
    test_loss = [
    float(x.replace("tensor(", "").replace(")", ""))
    for x in history['test_loss']
]

    epochs_range = range(1, 51)

    plt.figure(figsize=(12, 5))

    # Plot Accuracy
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history['train_acc'], label='Train')
    plt.plot(epochs_range, history['val_acc'], label='Val')
    plt.plot(epochs_range, history['test_acc'], label='Test')
    plt.title(f'{run_name} Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # Plot Loss
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history['train_loss'], label='Train')
    plt.plot(epochs_range, history['val_loss'], label='Val')
    plt.plot(epochs_range, test_loss, label='Test')
    plt.title(f'{run_name} Cross-Entropy Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    plt.savefig(f'{run_name}_metrics.png')
    print(f"Graphs saved as {run_name}_metrics.png")
    plt.show()

def run(i: int):
    data_path = Path(f'./yolo_cls_data/run_{i}').absolute()
    weights_path = Path('./yolov5s-cls.pt').absolute()
    project_path = Path(f'./run_{i}/train_cls').absolute()
    name = 'exp_102_classes'
    results_csv = f'custom_metrics_{i}.csv'
    main_yolo_csv = project_path / name / 'results.csv'
    total_epochs = 50

    history = []

    print("Starting training loop...")

    for epoch in range(1, total_epochs + 1):
        print(f"\n--- Epoch {epoch} ---")
        
        train.run(
            model=str(weights_path) if epoch == 1 else str(project_path / name / 'weights' / 'last.pt'),
            data=str(data_path),
            epochs=1,
            imgsz=224,
            project=str(project_path),
            name=name,
            exist_ok=True,
            workers=1
        )
        
        # Get metrics from the training CSV (Train Loss, Val Loss, Val Acc)
        t_loss, v_loss, v_acc = get_train_val_metrics(main_yolo_csv)
        
        print(f"Capturing Test metrics...")
        test_loss, test_acc = swap_and_evaluate('test2', data_path, project_path, name)
        
        print(f"Capturing Train accuracy...")
        t_loss2, train_acc = swap_and_evaluate('train', data_path, project_path, name)
        print(t_loss, t_loss2)  

        history.append({
            'epoch': epoch,
            'train_loss': t_loss,
            'train_acc': train_acc,
            'val_loss': v_loss,
            'val_acc': v_acc,
            'test_loss': test_loss,
            'test_acc': test_acc
        })
        
        pd.DataFrame(history).to_csv(results_csv, index=False)
        print(f"Epoch {epoch} | Train Acc: {train_acc:.4f} | Val Acc: {v_acc:.4f} | Test Acc: {test_acc:.4f}")
        print(f"Epoch {epoch} | Val Loss: {v_loss:.4f} | Test Loss: {test_loss:.4f}")

if __name__ == '__main__':
    for i in range(1, 3):
        print(f"\n================ Starting run_{i} ================\n")
        run(i)
    plot_final_metrics("custom_metrics_1.csv", "Run_1")
    plot_final_metrics("custom_metrics_2.csv", "Run_2")
    