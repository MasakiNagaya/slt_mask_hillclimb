import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import copy
import os
from common import get_model, get_dataloader, evaluate, save_log

# 学習設定
TRAIN_CONFIG = {
    'mnist_fc': {'epochs': 50, 'lr': 1.2e-3, 'batch_size': 60},
}

def get_pruning_score(final_weight, initial_weight, method):
    """
    各手法に基づいた重要度スコアを計算する関数
    """
    # 1. Random: 完全なランダムスコア
    if method == 'random':
        scores = torch.rand_like(initial_weight)
    
    # 2. Large Final: 学習後の絶対値
    elif method == 'large_final':
        scores = final_weight.abs()
    
    # 3. Large Final Same Sign: 符号一致かつ絶対値
    elif method == 'large_final_same_sign':
        # 符号が同じなら正の大きな値、異なれば負の値になる
        scores = final_weight * initial_weight.sign()
    
    else:
        raise ValueError(f"Unknown method: {method}")

    return scores

def train_model(model, model_name, device, epochs, lr):
    train_loader, test_loader = get_dataloader(model_name, batch_size=60)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    
    history = []
    print(f"Training for {epochs} epochs...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0
        correct = 0
        for data, target in train_loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
        
        if epoch % 10 == 0 or epoch == epochs:
            test_loss, test_acc = evaluate(model, test_loader, device)
            print(f"Epoch {epoch}/{epochs}: Train Acc {100.*correct/len(train_loader.dataset):.2f}%, Test Acc {test_acc:.2f}%")
            history.append({'epoch': epoch, 'test_acc': test_acc, 'train_loss': train_loss / len(train_loader)})
            
    return history, model.state_dict()

def run_score_process(model_name, initial_state, final_state_dict, method):
    """
    全レイヤーのスコアを計算して保持する
    """
    scores_dict = {}
    for name, param in initial_state.items():
        if name.endswith(".weight") and param.dim() in [2, 4]:
            w_i = param
            w_f = final_state_dict[name].to(w_i.device) if final_state_dict else None
            
            module_name = name.replace(".weight", "")
            # スコアの計算 (ここではまだ閾値処理しない)
            scores_dict[module_name] = get_pruning_score(w_f, w_i, method)

    return scores_dict

def main():
    parser = argparse.ArgumentParser(description='Generate Pruning Scores (LF, LFSS, Random)')
    parser.add_argument('--input', type=str, required=True, help='path to init_weights.pt')
    parser.add_argument('--output_dir', type=str, default='./scores', help='directory to save outputs')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    args = parser.parse_args()

    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 1. 入力ロード
    input_data = torch.load(args.input)
    model_name = input_data['model_name']
    initial_state = input_data['state_dict']
    
    config = TRAIN_CONFIG[model_name]
    base_name = os.path.splitext(os.path.basename(args.input))[0]

    # --- Method: Random ---
    print("\n--- Generating Scores: Random ---")
    scores_random = run_score_process(model_name, initial_state, None, 'random')
    
    torch.save({
        'model_name': model_name,
        'model_state': initial_state,
        'scores': scores_random,
        'method': 'random',
        'history': []
    }, os.path.join(args.output_dir, f"{base_name}_R{args.seed}.pt"))

    # --- Training for LF and LFSS ---
    model = get_model(model_name).to(device)
    model.load_state_dict(initial_state)
    history, final_state = train_model(model, model_name, device, config['epochs'], config['lr'])

    # --- Method: Large Final ---
    print("\n--- Generating Scores: Large Final ---")
    scores_lf = run_score_process(model_name, initial_state, final_state, 'large_final')
    
    torch.save({
        'model_name': model_name,
        'model_state': initial_state,
        'scores': scores_lf,
        'method': 'LF',
        'history': history
    }, os.path.join(args.output_dir, f"{base_name}_LF{args.seed}.pt"))

    # --- Method: Large Final Same Sign ---
    print("\n--- Generating Scores: LF Same Sign ---")
    scores_lfss = run_score_process(model_name, initial_state, final_state, 'large_final_same_sign')
    
    torch.save({
        'model_name': model_name,
        'model_state': initial_state,
        'scores': scores_lfss,
        'method': 'LFSS',
        'history': history
    }, os.path.join(args.output_dir, f"{base_name}_LFSS{args.seed}.pt"))

    print("\nScore generation completed.")

if __name__ == '__main__':
    main()