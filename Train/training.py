import torch
from tqdm import tqdm

def train(model,loader,criterion,optimizer,device):
    model.train()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    loop = tqdm(loader,desc="Training...")

    for inputs,labels in loop:
        inputs,labels = inputs.to(device),labels.to(device)

        optimizer.zero_grad()

        outputs = model(inputs)

        loss = criterion(outputs,labels)
        loss.backward()

        optimizer.step()

        running_loss += loss.item() * inputs.size(0)

        _,preticted = torch.max(outputs,dim=1)
        correct_predictions += (preticted == labels).sum().item()
        total_samples += labels.size(0)

        loop.set_postfix(loss=loss.item())
    
    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples

    return epoch_loss,epoch_acc

def evaluate(model,loader,criterion,optimizer,device):
    model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0


    with torch.no_grad():
        for inputs,labels in loader:
            inputs,labels = inputs.to(device),labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs,labels)

            running_loss += loss.item() * inputs.size(0)

            _,preticted = torch.max(outputs,dim=1)
            correct_predictions += (preticted == labels).sum().item()
            total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples
    epoch_acc = correct_predictions / total_samples

    return epoch_loss,epoch_acc




