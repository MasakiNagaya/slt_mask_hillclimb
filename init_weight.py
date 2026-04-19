import torch
import torch.nn.init as init
import argparse
import os
from common import get_model

def initialize_weights(model, method='KN'):
    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            if method == 'KN':
                init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif method == 'SKC':
                 # Supermask論文にある Signed Constant 初期化の例
                fan_in, _ = init._calculate_fan_in_and_fan_out(m.weight)
                std = (2.0 / fan_in) ** 0.5 # He init std
                with torch.no_grad():
                    m.weight.data = m.weight.data.sign() * std
            
            if m.bias is not None:
                init.constant_(m.bias, 0)

def main():
    parser = argparse.ArgumentParser(description='Initialize Model Weights')
    parser.add_argument('--model', type=str, default='mnist_fc', help='model name')
    parser.add_argument('--seed', type=int, default=0, help='random seed')
    parser.add_argument('--method', type=str, default='SKC', help='initialization method')
    args = parser.parse_args()

    base = "/home/mnagaya/Research/le4_img/exp8-HC-mnist/init_weights/"
    output_name = base + f'{args.method}-{args.seed}.pt'

    # シード固定
    torch.manual_seed(args.seed)
    
    # モデル構築と初期化
    model = get_model(args.model)
    initialize_weights(model, args.method)

    # 保存
    save_data = {
        'model_name': args.model,
        'seed': args.seed,
        'method': args.method,
        'state_dict': model.state_dict()
    }
    torch.save(save_data, output_name)
    print(f"Model initialized with {args.method} (seed={args.seed}) and saved to {output_name}")

if __name__ == '__main__':
    main()