import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import os
import argparse
from dataset import TripletFashionMNIST, get_transforms
from model import EmbeddingNet, TripletNet
from loss import TripletLoss

def train_epoch(train_loader, model, loss_fn, optimizer, device, log_interval=100):
    model.train()
    total_loss = 0
    for batch_idx, (data, target) in enumerate(train_loader):
        if not type(data) in (tuple, list):
            data = (data,)
        
        data = tuple(d.to(device) for d in data)

        optimizer.zero_grad()
        outputs = model(*data)
        
        if type(outputs) not in (tuple, list):
            outputs = (outputs,)
        
        # loss_inputs = outputs
        # if target is not None:
        #    target = target.to(device)
        #    loss_inputs += (target,)
            
        loss_outputs = loss_fn(*outputs)
        loss = loss_outputs[0] if type(loss_outputs) in (tuple, list) else loss_outputs
        
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        if batch_idx % log_interval == 0:
            print(f'Train Step: {batch_idx}/{len(train_loader)} \tLoss: {loss.item():.6f}')

    return total_loss / len(train_loader)

def main():
    parser = argparse.ArgumentParser(description='Train Triplet Network')
    parser.add_argument('--epochs', type=int, default=5, help='Number of epochs to train')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    parser.add_argument('--margin', type=float, default=1.0, help='Triplet loss margin')
    parser.add_argument('--save-path', type=str, default='model.pth', help='Path to save model')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Dataset
    transform = get_transforms()
    train_dataset = TripletFashionMNIST(root='./data', train=True, transform=transform, download=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)

    # Model
    embedding_net = EmbeddingNet()
    model = TripletNet(embedding_net).to(device)
    
    # Loss and Optimizer
    loss_fn = TripletLoss(margin=args.margin)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Training Loop
    for epoch in range(1, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        avg_loss = train_epoch(train_loader, model, loss_fn, optimizer, device)
        print(f"Epoch {epoch} Average Loss: {avg_loss:.4f}")

    # Save Model
    torch.save(embedding_net.state_dict(), args.save_path)
    print(f"Model saved to {args.save_path}")

if __name__ == '__main__':
    main()
